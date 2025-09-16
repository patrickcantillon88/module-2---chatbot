document.getElementById("sendBtn").onclick = async () => {
    const prompt = document.getElementById("userInput").value;
    const response = await fetch("http://127.0.0.1:8080/chatbot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt })
    });
    const reply = await response.text();
    document.getElementById("chatbox").innerHTML += `<p><strong>You:</strong> ${prompt}</p><p><strong>Bot:</strong> ${reply}</p>`;
};
