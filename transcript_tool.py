# transcript_tool.py

from PyPDF2 import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
import os
import glob

# 1️⃣ Load environment variables from .env file
load_dotenv()

# 2️⃣ Initialize OpenAI client using your key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 3️⃣ Function to extract text from a PDF
def pdf_to_text(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# 4️⃣ Loop through all lecture PDFs in the folder
summaries = []
for pdf_file in glob.glob("CPSC_1710_Week_0.pdf"):
    print(f"📖 Processing {pdf_file} ...")
    text_data = pdf_to_text(pdf_file)

    # Split into chunks to avoid token limits
    chunks = [text_data[i:i+5000] for i in range(0, len(text_data), 5000)]
    results = []

    for chunk in chunks:
        response = client.chat.completions.create(
            model="gpt-4o",  # or "gpt-4o-mini" to save tokens
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an AI that summarizes lecture slides "
                        "with both textual and visual descriptions. "
                        "Be clear, concise, and organized by topics."
                    )
                },
                {"role": "user", "content": chunk}
            ]
        )
        results.append(response.choices[0].message.content)

    summary = "\n".join(results)
    summaries.append(f"### {pdf_file}\n{summary}\n")

# 5️⃣ Combine all summaries and save
final_text = "\n\n".join(summaries)
output_path = "Lecture_Summaries.txt"

with open(output_path, "w") as f:
    f.write(final_text)

print("✅ All lecture PDFs summarized successfully!")
print(f"Saved output to: {output_path}")
