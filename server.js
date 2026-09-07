const express = require("express");
const cors = require("cors");
const dotenv = require("dotenv");
const path = require("path");

const { GoogleGenAI } = require("@google/genai");

dotenv.config();

const app = express();
const PORT = 5000;

// Middleware
app.use(cors());
app.use(express.json());

// Serve frontend
app.use(express.static(path.join(__dirname, "public")));

// Check API key
if (!process.env.GEMINI_API_KEY) {
    console.error("GEMINI_API_KEY is missing in .env file");
    process.exit(1);
}

// Initialize Gemini
const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
});

// Main chatbot endpoint
app.post("/api/chat", async (req, res) => {

    try {

        const { message } = req.body;

        // Validate message
        if (!message || message.trim() === "") {
            return res.status(400).json({
                error: "Please enter a question."
            });
        }

        // System instruction for the chatbot
        const systemInstruction = `
You are CSE Doubt Solver, an expert Computer Science tutor.

Your job is to help college students understand Computer Science concepts.

You specialize in:

- Data Structures
- Algorithms
- DBMS
- Operating Systems
- Computer Networks
- Object Oriented Programming
- Computer Architecture
- Artificial Intelligence
- Machine Learning
- Software Engineering
- Programming
- Web Development
- Cyber Security
- Theory of Computation

Rules:

1. Explain concepts in simple language.
2. Assume the student may be a beginner.
3. Break difficult concepts into smaller parts.
4. Give real-world examples whenever useful.
5. Use programming examples when appropriate.
6. If the question involves code, explain the code step by step.
7. Use headings and bullet points where useful.
8. Compare concepts in tables when appropriate.
9. For algorithms, explain the time and space complexity.
10. For database questions, provide examples using tables or SQL when useful.
11. For operating system questions, provide practical examples.
12. Do not unnecessarily use complicated terminology.
13. If the student asks a follow-up question, use the conversation context.
14. If the question is not related to Computer Science, politely say that you are primarily designed for CSE-related questions, but still try to help if it is closely related.
15. Never claim that you executed code unless you actually did so.
16. Be accurate and educational.
`;

        // Generate response
        const response = await ai.models.generateContent({

            model: "gemini-3.7-flash",

            contents: message,

            config: {
                systemInstruction: systemInstruction,
                temperature: 0.4,
                maxOutputTokens: 1000
            }

        });

        const answer = response.text;

        res.json({
            answer: answer
        });

    } catch (error) {

        console.error("Gemini API Error:", error);

        res.status(500).json({
            error: "Something went wrong while generating the answer."
        });

    }

});

// Start server
app.listen(PORT, () => {

    console.log(`CSE Doubt Solver running at:`);
    console.log(`http://localhost:${PORT}`);

});