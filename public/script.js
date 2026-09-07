const chatBox = document.getElementById("chatBox");

const messageInput =
    document.getElementById("messageInput");

const sendBtn =
    document.getElementById("sendBtn");

const loading =
    document.getElementById("loading");

const newChatBtn =
    document.getElementById("newChatBtn");


// Send message

async function sendMessage() {

    const message = messageInput.value.trim();

    if (!message) {
        return;
    }


    // Remove welcome screen

    const welcome =
        document.querySelector(".welcome");

    if (welcome) {
        welcome.remove();
    }


    // Add user message

    addMessage(message, "user");


    // Clear input

    messageInput.value = "";


    // Show loading

    loading.classList.remove("hidden");

    chatBox.scrollTop = chatBox.scrollHeight;


    try {

        const response = await fetch("/api/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })

        });


        const data = await response.json();


        loading.classList.add("hidden");


        if (!response.ok) {

            addMessage(
                data.error || "Something went wrong.",
                "bot"
            );

            return;
        }


        // Display AI response

        addMessage(
            formatResponse(data.answer),
            "bot"
        );


    } catch (error) {

        console.error(error);

        loading.classList.add("hidden");

        addMessage(
            "Unable to connect to the server. Please make sure the backend is running.",
            "bot"
        );

    }

}


// Add message to chat

function addMessage(message, sender) {

    const messageDiv =
        document.createElement("div");

    messageDiv.className =
        `message ${sender}`;


    const avatar =
        document.createElement("div");

    avatar.className =
        sender === "user"
            ? "avatar user-avatar"
            : "avatar bot-avatar";


    avatar.textContent =
        sender === "user"
            ? "👤"
            : "🤖";


    const content =
        document.createElement("div");

    content.className =
        "message-content";


    content.innerHTML = message;


    messageDiv.appendChild(avatar);

    messageDiv.appendChild(content);


    chatBox.appendChild(messageDiv);


    chatBox.scrollTop =
        chatBox.scrollHeight;

}


// Format Gemini response

function formatResponse(text) {

    let formatted = text;


    // Escape HTML

    formatted = formatted
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");


    // Code blocks

    formatted = formatted.replace(
        /```([\s\S]*?)```/g,
        '<pre class="code-block">$1</pre>'
    );


    // Bold

    formatted = formatted.replace(
        /\*\*(.*?)\*\*/g,
        "<strong>$1</strong>"
    );


    // Headings

    formatted = formatted.replace(
        /^### (.*)$/gm,
        "<h4>$1</h4>"
    );


    formatted = formatted.replace(
        /^## (.*)$/gm,
        "<h3>$1</h3>"
    );


    formatted = formatted.replace(
        /^# (.*)$/gm,
        "<h2>$1</h2>"
    );


    // Line breaks

    formatted = formatted.replace(
        /\n/g,
        "<br>"
    );


    return formatted;

}


// Enter key

messageInput.addEventListener(
    "keydown",
    function(event) {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {

            event.preventDefault();

            sendMessage();

        }

    }
);


// Send button

sendBtn.addEventListener(
    "click",
    sendMessage
);


// New chat

newChatBtn.addEventListener(
    "click",
    function() {

        chatBox.innerHTML = `

            <div class="welcome">

                <div class="welcome-icon">
                    🤖
                </div>

                <h2>
                    Hello! I'm your CSE Doubt Solver.
                </h2>

                <p>
                    Ask me any Computer Science question
                    and I'll explain it step by step.
                </p>

                <div class="suggestions">

                    <button class="suggestion">
                        What is a deadlock?
                    </button>

                    <button class="suggestion">
                        Explain binary search
                    </button>

                    <button class="suggestion">
                        What is normalization in DBMS?
                    </button>

                    <button class="suggestion">
                        Explain OOP concepts
                    </button>

                </div>

            </div>

        `;

        attachSuggestionEvents();

    }
);


// Suggestion buttons

function attachSuggestionEvents() {

    const suggestions =
        document.querySelectorAll(".suggestion");


    suggestions.forEach(
        button => {

            button.addEventListener(
                "click",
                function() {

                    messageInput.value =
                        this.textContent;

                    sendMessage();

                }
            );

        }
    );

}


attachSuggestionEvents();