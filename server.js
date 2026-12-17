require('dotenv').config();
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const pdfParse = require('pdf-parse');
const { Pinecone } = require('@pinecone-database/pinecone');
const Groq = require('groq-sdk');

const app = express();
const upload = multer({ storage: multer.memoryStorage() });

app.use(cors());
app.use(express.json());
app.use(express.static('public'));

// 1. Initialize Pinecone & Groq
const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const index = pinecone.index(process.env.PINECONE_INDEX_NAME);
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

// 2. Helper: Chunking Strategy (~1000 chars with 150-char overlap = 15% overlap)
function chunkText(text, sourceName = 'Pasted Text') {
  const chunkSize = 1000;
  const overlap = 150;
  const chunks = [];
  let start = 0;
  let position = 1;

  const cleanText = text.replace(/\s+/g, ' ').trim();

  while (start < cleanText.length) {
    const end = Math.min(start + chunkSize, cleanText.length);
    const slice = cleanText.slice(start, end);

    chunks.push({
      id: `chunk-${Date.now()}-${position}`,
      text: slice,
      metadata: {
        source: sourceName,
        title: sourceName,
        section: `Part ${position}`,
        position: position,
        text: slice,
      },
    });

    if (end === cleanText.length) break;
    start += chunkSize - overlap;
    position++;
  }

  return chunks;
}

// 3. Helper: Generate Embeddings via Jina AI (1024 dimensions)
async function getJinaEmbeddings(texts, task = 'retrieval.passage') {
  const response = await fetch('https://api.jina.ai/v1/embeddings', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${process.env.JINA_API_KEY}`,
    },
    body: JSON.stringify({
      model: 'jina-embeddings-v3',
      task: task,
      dimensions: 1024,
      input: texts,
    }),
  });

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Jina Embedding Error: ${err}`);
  }

  const data = await response.json();
  return data.data.map((item) => item.embedding);
}

// 4. Helper: Rerank Candidates via Jina Reranker
async function rerankChunks(query, documents, topN = 3) {
  const response = await fetch('https://api.jina.ai/v1/rerank', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${process.env.JINA_API_KEY}`,
    },
    body: JSON.stringify({
      model: 'jina-reranker-v2-base-multilingual',
      query: query,
      top_n: topN,
      documents: documents.map((d) => d.text),
    }),
  });

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Jina Rerank Error: ${err}`);
  }

  const data = await response.json();
  // Map reranked indices back to original metadata + relevance score
  return data.results.map((item) => ({
    ...documents[item.index],
    relevanceScore: item.relevance_score,
  }));
}

// 5. API Route: Ingest Text or File into Pinecone
app.post('/api/ingest', upload.single('file'), async (req, res) => {
  const startTime = Date.now();
  try {
    let rawText = req.body.text || '';
    let sourceName = 'Pasted Notes';

    if (req.file) {
      sourceName = req.file.originalname;
      if (req.file.mimetype === 'application/pdf') {
        const pdfData = await pdfParse(req.file.buffer);
        rawText = pdfData.text;
      } else {
        rawText = req.file.buffer.toString('utf-8');
      }
    }

    if (!rawText.trim()) {
      return res.status(400).json({ error: 'Please provide text or upload a file.' });
    }

    try {
      await index.deleteAll();
    } catch (e) {
      // Ignore if index is already empty
    }

    const chunks = chunkText(rawText, sourceName);
    const embeddings = await getJinaEmbeddings(
      chunks.map((c) => c.text),
      'retrieval.passage'
    );

    const vectors = chunks.map((chunk, i) => ({
      id: chunk.id,
      values: embeddings[i],
      metadata: chunk.metadata,
    }));

    await index.upsert({ records: vectors });
    //await index.upsert(vectors);

    res.json({
      message: 'Document indexed successfully!',
      chunksCount: chunks.length,
      timeMs: Date.now() - startTime,
    });
  } catch (error) {
    console.error('Ingest error:', error);
    res.status(500).json({ error: error.message });
  }
});

// 6. API Route: Retrieve -> Rerank -> Answer with Citations
app.post('/api/query', async (req, res) => {
  const startTime = Date.now();
  try {
    const { question } = req.body;
    if (!question || !question.trim()) {
      return res.status(400).json({ error: 'Please enter a question.' });
    }

    // Step A: Embed query & Retrieve Top-10 from Pinecone
    const [queryEmbedding] = await getJinaEmbeddings([question], 'retrieval.query');
    const searchResponse = await index.query({
      vector: queryEmbedding,
      topK: 10,
      includeMetadata: true,
    });

    const matches = searchResponse.matches || [];
    if (matches.length === 0) {
      return res.json({
        answer: 'No documents have been indexed yet. Please paste text or upload a file first.',
        citations: [],
        metrics: { timeMs: Date.now() - startTime, totalTokens: 0, estimatedCost: '$0.0000' },
      });
    }

    const candidateDocs = matches.map((m) => ({
      id: m.id,
      vectorScore: m.score,
      text: m.metadata.text,
      source: m.metadata.source,
      section: m.metadata.section,
      position: m.metadata.position,
    }));

    // Step B: Rerank top 10 down to top 3
    const topChunks = await rerankChunks(question, candidateDocs, 3);

    // Step C: Build numbered context for Groq LLM
    const formattedContext = topChunks
      .map((chunk, idx) => `[${idx + 1}] (Source: ${chunk.source}, ${chunk.section}): ${chunk.text}`)
      .join('\n\n');

    const systemPrompt = `You are a strict, accurate RAG assistant. Answer the user's question using ONLY the numbered context snippets provided below.
Rules:
1. Add inline citations like [1], [2], or [1][3] immediately after every claim supported by a snippet.
2. If the answer cannot be found in the provided context, strictly reply: "I could not find an answer to that in the provided document." Do not guess or use outside knowledge.
3. Keep the answer clear, direct, and well-structured.`;

    const completion = await groq.chat.completions.create({
      model: 'llama-3.1-8b-instant',
      temperature: 0.1,
      max_tokens: 512,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: `Context:\n${formattedContext}\n\nQuestion: ${question}` },
      ],
    });

    const answer = completion.choices[0]?.message?.content || 'No response generated.';
    const usage = completion.usage || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };

    // Rough cost estimate based on standard 70B token pricing (~$0.59/1M input, $0.79/1M output)
    const estCost =
      (usage.prompt_tokens * 0.00000059 + usage.completion_tokens * 0.00000079).toFixed(6);

    res.json({
      answer,
      citations: topChunks.map((c, idx) => ({
        number: idx + 1,
        source: c.source,
        section: c.section,
        relevanceScore: c.relevanceScore.toFixed(3),
        text: c.text,
      })),
      metrics: {
        timeMs: Date.now() - startTime,
        promptTokens: usage.prompt_tokens,
        completionTokens: usage.completion_tokens,
        totalTokens: usage.total_tokens,
        estimatedCost: `$${estCost}`,
      },
    });
  } catch (error) {
    console.error('Query error:', error);
    res.status(500).json({ error: error.message });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}`);
});