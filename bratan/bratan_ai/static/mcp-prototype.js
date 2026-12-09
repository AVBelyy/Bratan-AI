"use strict";
document.getElementById("run").addEventListener("click", async () => {
  const button = document.getElementById("run");
  const output = document.getElementById("result");
  button.disabled = true;
  output.textContent = "Running read-only MCP probe…";
  try {
    const response = await fetch("api/mcp-prototype", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Bratan-Request": "1" },
      body: JSON.stringify({ models: document.getElementById("models").checked }),
    });
    output.textContent = JSON.stringify(await response.json(), null, 2);
  } catch (error) {
    output.textContent = String(error);
  } finally {
    button.disabled = false;
  }
});
document.getElementById("consent-run").addEventListener("click", async () => {
  const button = document.getElementById("consent-run");
  const output = document.getElementById("result");
  button.disabled = true;
  output.textContent = "Checking consent with synthetic plans…";
  try {
    const response = await fetch("api/mcp-prototype", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Bratan-Request": "1" },
      body: JSON.stringify({ consent_only: true }),
    });
    output.textContent = JSON.stringify(await response.json(), null, 2);
  } catch (error) { output.textContent = String(error); }
  finally { button.disabled = false; }
});
