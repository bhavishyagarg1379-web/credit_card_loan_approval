const form = document.getElementById("loanForm");
const resultDiv = document.getElementById("result");
const submitBtn = document.getElementById("submitBtn");

const NUMERIC_FIELDS = [
  "age", "annual_income", "credit_score", "loan_amount", "loan_term",
  "employment_years", "existing_debt", "num_credit_cards",
  "num_late_payments", "dependents", "has_mortgage", "has_default_history"
];

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = "Processing...";

  const formData = new FormData(form);
  const payload = {};
  NUMERIC_FIELDS.forEach((f) => {
    payload[f] = Number(formData.get(f));
  });

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error("Server error: " + res.status);

    const data = await res.json();
    showResult(data);
  } catch (err) {
    resultDiv.className = "result error";
    resultDiv.innerHTML = `<h2>⚠️ Error</h2><p>${err.message}</p>`;
    resultDiv.classList.remove("hidden");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Check Approval";
  }
});

function showResult(data) {
  const cls = data.approved === 1 ? "approved" : "rejected";
  resultDiv.className = `result ${cls}`;
  resultDiv.innerHTML = `
    <h2>${data.approved === 1 ? "✅ Loan Approved" : "❌ Loan Rejected"}</h2>
    <p>${data.message}</p>
    <div class="prob">
      Approval Probability: ${data.approval_probability}%
    </div>
    <div class="risk">Risk Level: <strong>${data.risk_level}</strong></div>
  `;
  resultDiv.classList.remove("hidden");
  resultDiv.scrollIntoView({ behavior: "smooth", block: "nearest" });
}