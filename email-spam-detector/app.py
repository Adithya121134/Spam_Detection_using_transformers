"""Gradio web UI.  Run:  python app.py"""
import gradio as gr

from src.predict import SpamDetector

detector = SpamDetector("models/spam-distilbert")

EXAMPLES = [
    ["Meeting moved", "Hi team, the project sync is now at 3 PM in room B. Please bring the Q3 report."],
    ["WINNER!!!", "Congratulations! You've been selected to receive a $1000 Walmart gift card. Click http://bit.ly/claim-now to claim your prize before it expires!"],
    ["Invoice attached", "Dear customer, your account has been suspended. Verify your password immediately to avoid permanent closure."],
]


def classify(subject, body):
    if not body.strip():
        return {}, "Please paste an email body."
    r = detector.predict(body, subject)
    verdict = "🚨 SPAM" if r["label"] == "spam" else "✅ Not spam (ham)"
    return ({"spam": r["spam_probability"], "ham": r["ham_probability"]}, verdict)


demo = gr.Interface(
    fn=classify,
    inputs=[gr.Textbox(label="Subject (optional)"),
            gr.Textbox(label="Email body", lines=10)],
    outputs=[gr.Label(label="Probabilities"), gr.Textbox(label="Verdict")],
    examples=EXAMPLES,
    title="Email Spam Detector (DistilBERT)",
    description="Fine-tuned Transformer that classifies emails as spam or ham.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
