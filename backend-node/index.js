const express = require("express");
const axios = require("axios");
const cors = require("cors");

const app = express();
app.use(cors());
app.use(express.json());

// Request logging middleware
app.use((req, res, next) => {
    const start = Date.now();
    console.log(`[${new Date().toISOString()}] ${req.method} ${req.url}`);
    res.on('finish', () => {
        const duration = Date.now() - start;
        console.log(`[${new Date().toISOString()}] ${req.method} ${req.url} ${res.statusCode} - ${duration}ms`);
    });
    next();
});

const MATRIMONIAL_RULES = `Review the given matrimonial profile and output JSON.

Rules:
1. JUDGE FAIRLY: If the profile is clean and looks like a real person, give a score of 90-100. 
2. REMOVED DATA: Do not mention issues that are not present in the current data.
3. JUNK CHECK: Only flag if you see obvious filler text (like random letters 'asdf'), placeholder names, or 'Lorem Ipsum' text.

Example 1 (CLEAN):
- name: Salu Kumar
- dob: 2008-02-13
- occupation: Developer
Output: {"score": 95, "isAbusive": false, "reason": "Profile is clean and complete."}

Example 2 (JUNK):
- name: lead lead
- occupation: Test
- aboutMe: Lorem Ipsum...
Output: {"score": 15, "isAbusive": false, "reason": "Contains filler name and placeholder text."}

Scoring Table:
- 90-100: Normal, genuine user.
- 0-39: Definitely junk, fake, or filler data.

Output ONLY JSON:
{
  "score": number,
  "isAbusive": boolean,
  "reason": "Be specific. If clean, say 'Profile is clean'."
}`;

app.post("/api/ask", async (req, res) => {
    try {
        const {
            prompt,
            system_prompt = MATRIMONIAL_RULES, // Use default rules if not provided
            temperature,
            max_tokens,
            stream = false
        } = req.body;

        console.log(`[DEBUG] New Request to AI Service. Stream=${stream}`);


        const response = await axios.post("http://localhost:8001/generate", {
            prompt,
            system_prompt,
            temperature,
            max_tokens,
            stream
        }, {
            responseType: stream ? 'stream' : 'json',
            timeout: 60000
        });

        if (stream) {
            res.setHeader('Content-Type', 'application/json');
            response.data.on('data', (chunk) => res.write(chunk));
            response.data.on('end', () => res.end());
        } else {
            // Parse the JSON string from Python into a clean object
            let cleanResult;
            try {
                // If the Python service returned raw JSON string, parse it
                cleanResult = typeof response.data.response === 'string' ? 
                              JSON.parse(response.data.response) : 
                              response.data.response;
            } catch (e) {
                console.warn("[WARN] Failed to parse LLM JSON:", e.message);
                cleanResult = response.data.response;
            }
            res.json({ result: cleanResult, stats: response.data.stats });
        }


    } catch (err) {
        console.error(`[ERROR] LLM Service unreachable or failed: ${err.message}`);
        res.status(500).json({ error: "LLM error", message: err.message });
    }
});




app.listen(5000, () => {
    console.log("------------------------------------------");
    console.log("Node Backend running on http://localhost:5000");
    console.log("------------------------------------------");
});