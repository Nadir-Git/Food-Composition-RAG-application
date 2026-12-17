# Pakistan Food Composition RAG

A free question-answering app for the **Food Composition Table for Pakistan (Revised 2001)**: 198 foods, 17 traditional dishes, 9 weaning and supplementary mixes, daily allowances, recipes and methods.

Built with Python, FAISS, FastEmbed, Groq and Gradio. Only three files: `app.py`, `requirements.txt`, `readme.md`.

## Why there is no PDF to upload

The book is a scan. Its PDF has no text layer, so a normal PDF loader reads nothing from it. The tables were transcribed into `app.py` and compared with the scan by OCR and by eye. The app does not need the PDF.

## How it works

1. **Startup:** 238 records are embedded with `all-MiniLM-L6-v2` and stored in a FAISS index.
2. **Plan:** a small Groq model turns the question (English, Urdu or Roman Urdu) into a lookup plan.
3. **Retrieve:** FAISS search plus food-name matching finds the records.
4. **Compute:** rankings, averages and portion totals are calculated in Python over the full table, not by the language model.
5. **Answer:** a Groq model answers from those records only and cites them, for example `[Sr. 62]`.

Click **Show the book data used for this answer** under any answer to check the numbers.

## Step 1: Get a free Groq API key

Sign in at https://console.groq.com, open **API Keys**, create a key and copy it. Never put the key in a file on GitHub.

## Step 2: Upload to GitHub

1. On https://github.com choose **New repository**, give it a name and click **Create repository**.
2. Click **uploading an existing file** (or **Add file > Upload files**).
3. Drag in `app.py`, `requirements.txt` and `readme.md`. They must be at the top level, not in a folder.
4. Click **Commit changes**.

## Step 3: Deploy on Render

1. On https://dashboard.render.com choose **New > Web Service** and connect the GitHub repository.
2. Fill in:

| Setting | Value |
|---|---|
| Language | Python 3 |
| Build Command | `pip install -r requirements.txt && python app.py --warmup` |
| Start Command | `python app.py` |
| Instance Type | Free |

3. Under **Environment Variables** add:

| Key | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key |
| `PYTHON_VERSION` | `3.13.5` |

4. Click **Deploy Web Service**. When the log shows `Running on local URL`, open the `onrender.com` link.

`--warmup` downloads the embedding model during the build, so later starts do not have to.

## Run on Google Colab

Cell 1: upload `app.py` and `requirements.txt`, then install.

```python
from google.colab import files
files.upload()
!pip install -q -r requirements.txt
```

Cell 2: enter the key and start the app.

```python
import os
from getpass import getpass
os.environ["GROQ_API_KEY"] = getpass("Groq API key: ")
!python app.py
```

Open the `gradio.live` link that is printed. It works while the cell is running.

## Free tier limits

- **Render:** a free service sleeps after 15 minutes without visitors. The next visit takes a minute or more to load.
- **Groq:** free limits are per model, per minute and per day. The app tries three models in turn. If all are used up, it still shows the matching data from the book. See your limits at https://console.groq.com/settings/limits.

## Optional settings (environment variables)

| Variable | Default |
|---|---|
| `GROQ_MODELS` | `openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b` |
| `GROQ_PLANNER_MODEL` | `openai/gpt-oss-20b` |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |

If Groq retires a model, change the name here. No code change is needed.

## About the data

- Values are per 100 g of edible portion, as printed. `-` means not reported, not zero.
- Doubtful printed values are kept and flagged. Examples: okra vitamin A (70830 RE), cheese energy (35 kcal, although its protein, fat and carbohydrate give about 347), turmeric thiamin (16.8 mg).
- The energy check uses 4 kcal/g for protein and carbohydrate and 9 kcal/g for fat. It is an added check, not part of the book.
- The preface, methods and recipe steps are condensed. The bibliography is only summarised.
- Extra search names such as "okra" or "rajma" were added to help searching.

## Troubleshooting

| Problem | Fix |
|---|---|
| "GROQ_API_KEY is not set" | Add it in Render under **Environment**, then redeploy |
| "Groq rejected the API key" | Create a new key and check for extra spaces |
| "Free Groq limit is used up" | Wait a minute, or until the next day |
| Log says "Using the offline backup" | The model download failed. The app still works with simpler search; redeploy to retry |

## Source

Food Composition Table for Pakistan (Revised 2001). Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar; UNICEF, Islamabad; Ministry of Planning and Development, Government of Pakistan.

For information and research only. Not medical advice.
