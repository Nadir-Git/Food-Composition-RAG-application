"""
Pakistan Food Composition RAG
=============================
Ask questions about the "Food Composition Table for Pakistan (Revised 2001)".

Stack : Python + FAISS + FastEmbed (all-MiniLM-L6-v2, ONNX, no PyTorch) + Groq + Gradio
Runs  : Google Colab (free) and Render (free, 512 MB RAM)

Why the data is inside this file
--------------------------------
The source PDF is a scan: it has no text layer, so PDF loaders return nothing.
Its tables were transcribed once and checked against the scan (OCR and by eye).
That keeps the project to 3 files and needs no OCR and no PDF at run time.

How a question is answered
--------------------------
1. PLAN      a small Groq model turns the question (any language) into a JSON plan.
             If Groq is unavailable, keyword rules build the plan instead.
2. RETRIEVE  FAISS vector search + food-name matching find the relevant records.
3. COMPUTE   rankings, averages and portion sums are calculated in Python, not by
             the LLM, over ALL foods (vector search alone cannot find a "highest").
4. ANSWER    a Groq model writes the answer from those records only, with Sr. No.
"""

import difflib
import json
import os
import re
import sys
import time
import zlib

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np

# ----------------------------------------------------------------------------
# 1. SETTINGS (every one can be overridden with an environment variable)
# ----------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
# Tried in order. If one is rate limited or retired, the next one is used.
ANSWER_MODELS = [m.strip() for m in os.getenv(
    "GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b").split(",") if m.strip()]
PLANNER_MODEL = os.getenv("GROQ_PLANNER_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CACHE_DIR = os.getenv("MODEL_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache"))
MAX_CONTEXT_CHARS = 9000     # keeps one answer inside Groq's free tokens-per-minute limit
MAX_QUESTION_CHARS = 1000

# ----------------------------------------------------------------------------
# 2. DATA: composition of 198 foods, amounts per 100 g of edible portion
# ----------------------------------------------------------------------------
# key, label, unit: same order as the columns in the book (4-10, then 11-22)
NUTRIENTS = [
    ("energy", "Energy", "kcal"), ("moisture", "Moisture", "g"), ("protein", "Protein", "g"),
    ("fat", "Fat", "g"), ("carbohydrate", "Carbohydrate", "g"), ("fibre", "Fibre", "g"), ("ash", "Ash", "g"),
    ("calcium", "Calcium", "mg"), ("phosphorus", "Phosphorus", "mg"), ("iron", "Iron", "mg"),
    ("zinc", "Zinc", "mg"), ("iodine", "Iodine", "ppm"), ("thiamin", "Thiamin (B1)", "mg"),
    ("riboflavin", "Riboflavin (B2)", "mg"), ("niacin", "Niacin (B3)", "mg"), ("vitamin_c", "Vitamin C", "mg"),
    ("beta_carotene", "Beta-carotene", "mcg"), ("vitamin_a", "Vitamin A", "RE"), ("cholesterol", "Cholesterol", "mg"),
]
NKEYS = [n[0] for n in NUTRIENTS]
LABEL = {k: l for k, l, _ in NUTRIENTS}
UNIT = {k: u for k, _, u in NUTRIENTS}

# "#code|category|book page"  then  "Sr|English|Urdu|Scientific|cols 4-10|cols 11-22"
# "-" = not reported in the book. Spellings are kept as printed.
FOOD_DATA = """
#A|Cereal and Cereal Products|6
1|Barley Whole grain flour|Jou|Hordeum Vulgare|339 12.9 9.6 2.5 72.6 5.3 3.2|48 235 4.4 2.0 - 0.35 0.17 5.5 0 10 0 0
2|Corn Whole grain flour|Makai|Zea Mays-L|276 13.1 9.6 3.2 70.0 1.8 1.1|12 223 2.2 1.7 45 0.38 0.11 1.9 0 198 47 0
3|Corn Flakes|Makai|Zea Mays-L|375 3.7 7.4 0.4 78.6 1.5 2.5|13 45 2.0 0.3 - 0.41 0.10 2.1 0 0 140 0
4|Corn Bread|Makai|Zea Mays-L|203 51.5 5.4 2.5 38.8 1.2 0.7|13 157 2.2 0.2 - 0.21 0.11 2.1 0 270 0 0
5|Millet Pearl Whole grain flour|Bajra|Pennisetum Typhoides|345 11.6 10.5 4.0 69.0 1.7 2.2|26 274 6.5 1.7 - 0.36 0.15 3.3 0 32 0 0
6|Oat Whole grain flour|Jei|Avena Sativa|354 10.9 12.6 5.9 63.2 9.5 2.9|46 372 4.2 3.9 16 0.35 0.09 1.6 0 0 0 0
7|Rye Whole grain flour|Rei|Secale Cereale|334 12.1 12.1 2.2 71.1 1.9 1.7|36 340 3.0 5.6 - 0.42 0.22 1.6 0 0 0 0
8|Rice Polished|Chaval|Oryza Sativa|360 12.1 6.7 0.9 79.5 0.4 0.5|18 128 1.5 1.2 - 0.13 0.04 2.0 0 0 0 0
9|Rice Polished Boiled|Chaval|Oryza Sativa|163 67.6 3.2 0.3 28.8 0.1 0.2|4 68 0.6 1.7 - 0.03 0.01 0.3 0 0 0 0
10|Rice Polished Fried|Chaval|Oryza Sativa|268 52.3 4.4 12.4 33.7 0.6 0.9|16 65 0.8 1.5 - 0.02 0.00 0.5 0 0 0 0
11|Rice Flakes|Chaval|Oryza Sativa|346 12.2 6.6 1.2 77.2 0.7 2.0|20 238 20.2 1.2 - 0.21 0.05 4.0 0 0 0 0
12|Sorghum whole grain flour|Cheri|Sorghum vulgare|341 11.4 10.2 3.9 72.2 2.0 1.8|31 293 4.5 1.0 - 0.40 0.15 3.5 0 47 0 0
#A|Cereal and Cereal Products|8
13|Sorghum Bread|Cheri|Sorghum vulgare|267 29.0 5.3 3.4 56.8 3.4 2.0|38 227 7.5 6.0 - 0.37 0.12 3.1 0 0 0 0
14|Vermicelli|Savian|Sorghum vulgare|345 12.6 9.6 0.6 74.6 0.2 0.7|35 106 1.9 2.3 - 0.19 0.05 1.9 0 0 0 0
15|Wheat Whole grain flour|Atta|Triticum aestivum|357 12.7 10.0 1.2 75.1 1.0 0.9|32 108 4.5 2.9 - 0.30 0.06 1.8 0 0 0 0
16|Wheat flour refined|Maida|Triticum aestivum|350 12.7 10.8 1.4 75.8 0.8 0.9|27 261 2.6 2.0 8 0.24 0.08 2.4 0 0 0 0
17|Wheat flour granular|Suji|Triticum aestivum|370 9.5 10.2 2.0 77.3 0.5 0.5|20 45 3.2 2.7 8 0.28 0.12 2.6 0 0 0 0
18|Wheat Bread|Nan|Triticum aestivum|369 10.9 10.3 1.7 75.5 1.0 1.1|34 300 3.3 2.2 - 0.28 0.09 0 0 0 0 0
19|Wheat Bread|Chapati|Triticum aestivum|259 30.9 8.8 1.2 57.0 0.8 1.6|81 56 5.6 2.0 - 0.00 0.00 0 0 0 0 0
20|Wheat Bread|Parata|Triticum aestivum|364 27.4 8.6 21.4 39.8 1.9 1.8|43 274 4.6 1.8 - 0.00 0.00 0 0 0 0 0
21|Wheat Bread|Puri|Triticum aestivum|293 37.2 8.6 9.1 44.3 0.0 0.8|17 70 2.7 1.6 - 0.00 0.00 0 0 0 0 0
22|Wheat Bread|Double Roti|Triticum aestivum|263 35.4 8.4 1.3 54.8 1.5 1.3|26 186 1.9 1.8 - 0.17 0.06 0.9 0 0 0 0
23|Wheat Flour|Biscuit|Triticum aestivum|440 9.2 9.1 7.2 73.7 0.5 0.7|22 69 1.3 1.8 6 1.11 0.06 0.5 0 0 0 0
#B|Legumes|10
24|Broad Bean Raw|Lobia|Vicia Faba|341 11.9 25.8 1.4 53.2 5.8 3.1|111 411 5.7 3.1 - 0.50 0.26 2.5 6 78 8 0
25|Broad Bean Cooked|Lobia|Vicia Faba|175 58.5 14.2 1.2 20.9 2.7 2.5|43 170 1.7 2.6 - 0.46 0.28 2.3 2 54 12 0
26|Chickpea Raw|Channa|Cicer arietinum|360 9.8 20.5 3.8 60.7 3.9 2.9|128 330 5.8 3.4 - 0.44 0.19 1.8 8 0 7 0
27|Chickpea Cooked|Channa|Cicer arietinum|187 51.9 12.4 3.8 28.8 3.7 1.3|111 194 3.1 2.8 - 0.16 0.19 1.6 0 0 0 0
28|Cow Pea Raw|Rawan|Vigna unguiculat|346 9.5 22.1 1.4 62.2 4.2 3.2|125 433 7.1 3.4 - 0.75 0.18 2.1 0 12 5 0
29|Cow Pea Cooked|Rawan|Vigna unguiculat|116 67.3 9.5 0.9 20.3 1.6 1.1|59 157 2.3 2.8 - 0.53 0.20 2.1 0 12 - 0
30|Kidney Bean Raw|Moth|Phaseolus vulgaris|339 10.4 22.0 1.6 59.6 4.5 3.5|154 439 7.0 2.8 - 0.59 0.17 2.0 4 0 1 0
31|Kidney Bean Cooked|Moth|Phaseolus vulgaris|154 59.2 11.4 1.0 25.7 1.9 1.8|46 169 3.6 2.1 - 0.54 0.16 2.0 5 0 - 0
32|Lentil raw|Masur|Lens culinaris|348 10.0 24.8 1.1 59.7 3.6 3.0|128 348 10.9 3.9 - 0.37 0.26 2.2 3 0 6 0
33|Lentil cooked|Masur|Lens culinaris|178 68.3 11.2 1.4 16.6 2.0 2.0|69 121 2.2 3.0 - 0.14 0.20 2.4 0 0 - 0
#B|Legumes|12
34|Mung Bean raw|Mung|Vigna Radiata|337 6.8 22.5 1.4 63.8 3.5 3.4|133 315 6.1 2.7 - 0.44 0.25 2.0 10 82 11 0
35|Mung Bean cooked|Mung|Vigna Radiata|120 66.5 9.2 0.7 23.4 1.0 1.4|57 176 2.3 2.2 - 0.15 0.19 1.6 2 53 12 0
36|Mash Bean Raw|Mash|Phaseolus Radiatus|363 7.5 23.4 1.5 62.2 2.2 3.2|140 227 6.0 2.6 - 0.43 0.22 3.4 10 75 114 0
37|Mash Bean Cooked|Mash|Phaseolus Radiatus|158 62.5 10.6 1.0 22.5 1.7 1.7|65 84 3.3 2.0 - 0.38 0.20 3.4 18 70 0 0
38|Pigeon Pea Raw|Arhar|Cajanus cajan|345 9.7 21.0 1.6 64.6 1.3 3.6|130 272 4.6 2.8 - 0.43 0.19 2.0 3 20 3 0
39|Pigeon Pea Cooked|Arhar|Cajanus cajan|135 70.2 8.8 0.8 17.1 1.9 1.2|65 137 2.0 2.2 - 0.41 0.19 1.1 0 0 0 0
40|Pea Garden Raw|Matter|Pisum Sativum|336 12.0 23.1 1.2 58.2 4.8 2.2|165 363 5.2 1.2 13 0.56 0.18 2.0 2 70 64 0
41|Pea Garden Cooked|Matter|Pisum Sativum|84 73.7 8.8 0.6 15.5 0.5 0.9|74 200 3.5 0.7 - 0.50 0.16 1.8 25 60 0 0
42|Soybean Seed||Glycine Max-L|411 9.5 36.0 18.3 28.9 4.3 4.8|229 545 7.6 4.9 - 1.00 0.30 2.3 0 21 2 0
43|Sunflower Seed||Helianthus annus|236 6.3 24.1 28.5 33.3 5.4 2.4|77 506 6.1 5.1 - 1.20 0.19 2.9 0 0 5 0
#C|Vegetables|14
44|Bath Sponge|Tori|Luffa segyptice|18 94.0 1.0 0.2 4.0 0.7 0.4|7 54 0.8 - - 0.03 0.04 0.3 10 28 100 0
45|Bottle Gourd|Kaddu|Legenaria vulgaris|15 94.8 1.1 0.2 3.6 0.7 0.5|12 38 0.8 - - 0.02 0.02 0.6 9 10 21 0
46|Bitter Gourd|Karela|Momordica charentia|19 93.0 1.1 0.2 4.4 1.1 0.7|21 41 2.0 - - 0.06 0.04 0.3 64 108 55 0
47|Bringal|Baingan|Solanum melongena|26 88.7 1.2 0.3 5.8 0.7 0.4|21 39 1.0 0.6 - 0.08 0.05 0.3 6 53 8 0
48|Cauliflower|Phool Gobhi|Brassica oleracea botrytis|27 92.7 1.8 0.2 4.8 0.7 0.6|25 43 0.8 0.3 - 0.07 0.07 0.4 48 55 2 0
49|Cucumber|Khira|Cucumis sativus|16 95.1 0.8 0.1 3.2 0.5 0.5|18 24 0.5 0.2 - 0.03 0.04 0.3 24 26 7 0
50|Cabbage|Band Gobhi|Bressica oleracea capitata|23 92.0 1.5 0.2 4.8 0.9 0.6|52 45 0.5 0.2 - 0.06 0.05 0.3 57 240 13 0
51|Kulfa|Sag kulfa|Portulaca Oleracea|23 92.0 1.7 0.3 3.4 0.7 1.5|109 35 5.0 - - 0.08 0.14 0.6 32 660 719 0
52|Lady Finger|Bhindi|Hibiscus esculentus|35 88.4 2.1 0.2 7.9 1.1 1.0|74 58 1.2 - 4 0.07 0.08 0.8 19 52 70830 0
53|Lettuce|Salad|Lactuca sativum|18 94.1 1.3 0.2 3.1 0.6 0.8|49 33 1.5 0.3 - 0.06 0.11 0.4 12 919 190 0
54|Mountain ebony|Kutchnar|Bauhinia variegata|56 82.1 2.2 0.5 13.0 1.3 1.1|56 54 5.3 - - 0.02 0.10 1.4 9 0 437 0
#C|Vegetables|16
55|Mustard leaves|Sag Sarson|Brassica compestris var Sarson|55 86.8 3.7 0.4 7.3 1.1 1.2|172 54 8.9 - - 0.06 0.15 0.5 40 1620 1056 0
56|Moongra|Mongra|Raphus sativus|25 90.5 2.0 0.2 4.6 0.6 1.0|122 45 4.3 - - 0.08 0.25 1.1 57 0 0 0
57|Mint Leaves|Podina|Mentha viridis|38 87.3 3.2 0.6 6.6 1.5 1.8|184 59 9.0 - - 0.15 0.39 1.1 27 2388 1090 0
58|Mushroom|Khumbi|Agaricus campestris|16 91.7 2.8 0.2 3.3 0.8 0.8|9 108 0.7 0.2 - 0.10 0.37 4.6 4 0 26 0
59|Pepper Sweet|Mirch|Capsicum annum|25 92.3 1.3 0.3 4.8 1.3 0.6|12 31 0.9 0.1 - 0.07 0.06 1.0 134 660 63 0
60|Pepper Hot|Mirch suruk|Capsicum frutescens|35 89.3 1.8 0.3 9.3 2.1 0.6|13 28 0.6 0.1 - 0.09 0.12 0.7 191 400 42 0
61|Pumpkin|Halva Kaddu|cucrubita maxima|44 86.8 1.2 0.2 10.3 0.9 0.8|27 30 0.6 0.3 - 0.05 0.09 0.6 13 1500 160 0
62|Spinach|Palak|Spinacia oleracea|27 92.7 2.1 0.4 4.2 0.6 1.1|76 84 4.3 0.5 7 0.13 0.40 0.6 57 4991 672 0
63|Tomato|Tamatar|Lycopersicum esculentum|21 93.5 1.1 0.2 4.1 0.5 0.7|14 27 0.7 0.1 10 0.07 0.04 0.5 23 424 62 0
64|Tinda|Tinda|Citrulus fistulosus|23 93.5 1.9 0.1 3.6 0.7 0.6|20 36 1.1 - - 0.07 0.01 0.4 31 192 0 0
#D|Roots and Tubers|18
65|Beet Root|Chakunder|Beta vulgaris|45 81.0 1.6 0.2 9.9 0.8 0.9|31 39 0.7 - - 0.02 0.04 0.3 7 20 678 0
66|Carrots|Gajor|Daucus carota|37 82.5 0.9 0.2 9.2 0.9 0.7|42 24 1.5 0.2 8 0.05 0.05 0.7 10 8836 2813 0
67|Colocasia|Arvi|Colocasia antiquorum|89 69.7 1.9 0.2 21.2 0.8 1.3|29 73 1.1 - - 0.12 0.03 0.6 3 24 0 0
68|Garlic Bulb|Lahsen|Allium sativum|121 61.0 3.7 0.3 25.7 0.8 1.2|26 122 1.4 1.2 - 0.21 0.06 0.3 9 0 0 0
69|Ginger|Adrak|Zingiber officinale|53 78.1 1.7 0.7 11.3 1.7 1.1|17 59 1.7 0.3 - 0.01 0.03 1.5 3 46 0 0
70|Onion|Piaz|Allium|44 83.1 1.4 0.2 9.8 0.7 0.6|29 47 0.7 0.2 82 0.05 0.03 0.3 10 9 0 0
71|Potato|Alu|Solanum tuberosum|83 77.1 1.9 0.2 19.3 0.4 0.8|9 47 0.8 0.4 9 0.10 0.04 1.3 15 24 0 0
72|Reddish|Mooli|Raphanus sativus|23 92.8 1.2 0.1 4.6 0.7 0.8|33 28 1.1 0.3 - 0.03 0.03 0.3 26 4 912 0
73|Turnip|Shalgum|Brassica rapa|26 80.4 1.1 0.2 5.9 1.0 0.6|33 30 0.46 0.3 - 0.04 0.05 0.5 25 15 0 0
#E|Spices and Condiments|20
74|Caraway|Ajvain|Carum capticum|377 6.4 19.1 17.5 43.8 11.9 6.5|1147 483 15.5 5.5 - 0.00 0.00 0.0 0 0 36 0
75|Cardamon|Lachi|Elettana Cardamomum|326 10.1 12.5 5.1 60.3 9.5 5.4|75 182 19.7 0.15 - 0.87 0.70 1.2 0 0 0 0
76|Cinnamon|Dal Chenee|Cinnamonum Zeylanicum|259 8.8 6.1 1.9 64.6 26.5 4.2|415 69 15.0 2.0 - 0.10 0.40 2.4 0 0 26 0
77|Cumin Seed|Zera|Cuminum Cyminum|336 12.8 17.6 9.6 34.2 18.7 7.1|970 431 25.3 4.8 - 0.55 0.36 2.6 3 522 127 0
78|Liquorice root|Molut|Glycerrhiza glabra|212 9.2 6.3 1.7 43.6 31.5 7.7|578 264 49.8 - - 0.00 0.00 0.0 0 0 0 0
79|Clove|Loung|Syzygium Aromaticum|304 9.1 8.1 8.1 63.4 9.1 6.4|705 132 5.5 1.1 - 0.10 0.18 2.1 0 253 53 0
80|Turmeric|Haldi|Curcuma domestica|365 11.0 8.5 6.6 67.6 3.2 5.3|145 268 16.8 4.4 - 16.8 0.05 0.1 3 80 0 0
81|Coriander|Dhania|Coriandrum sativum|327 11.6 14.6 13.5 27.8 31.9 4.7|590 380 16.7 4.7 - 0.22 0.35 1.1 0 942 0 0
82|Pepper Black|Siah Mirch|Piper Nigrum|268 6.4 16.1 2.9 56.9 1.0 17.2|280 277 20.8 1.4 - 0.00 0.00 0.0 0 0 19 0
#F|Fruits|22
83|Apple|Seb|Malus Sylvestris|57 84.7 0.4 0.3 13.9 0.8 0.3|11 10 0.6 0.1 8 0.03 0.03 0.2 8 39 5 0
84|Apricot|Khubani|Prunus armeniaca|53 85.2 0.8 0.3 12.5 0.8 0.6|23 24 0.9 0.3 - 0.04 0.05 0.7 10 1667 261 0
85|Banana Ripe|Kela|Musa Paradisiaca|96 73.5 1.3 0.4 23.6 0.5 0.8|12 30 0.7 0.2 - 0.03 0.05 0.6 10 98 8 0
86|Black Berry|Gurguray|Rubus fruticusus|64 83.0 1.1 0.5 13.0 2.5 0.6|20 27 2.8 0.3 - 0.10 0.01 12.5 9 7 16 0
87|Dates Dried|Khajur|Phoenix dectylifera|293 17.7 2.9 0.5 77.3 3.3 1.8|46 68 3.0 0.2 - 0.04 0.07 1.2 2 0 2 0
88|Dates Fresh|Khajur|Phoenix dectylifera|131 64.3 1.2 0.4 31.6 2.3 1.0|37 35 0.8 0.3 - 0.07 0.05 0.6 12 0 5 0
89|Fig Fresh|Angeer|Ficus Carica|76 80.1 1.2 0.3 17.3 1.7 0.6|82 32 2.1 0.2 - 0.06 0.05 0.5 2 82 14 0
90|Grapes|Angoor|Vitis vinifera blue|74 82.0 0.5 0.3 16.2 1.0 0.5|23 22 0.9 0.1 - 0.10 0.03 0.2 6 30 7 0
91|Grapes|Angoor|Vitis vinifera green|71 83.0 0.5 0.3 15.0 1.0 0.6|20 28 0.7 0.1 - 0.10 0.06 0.2 4 50 7 0
92|Guava whole|Amrud|Psidium guajava|73 79.9 1.0 0.4 15.3 5.6 0.6|20 26 0.9 0.2 - 0.05 0.07 1.0 217 160 79 0
93|Jaman|Jaman|Eugenia Jumbus|82 85.0 1.0 0.2 13.3 0.3 0.5|6 19 1.0 - - 0.00 0.01 0.2 21 0 0 0
94|Lemon|Limu|Citrus limon c.v.Lisbon|30 89.4 0.7 0.7 8.5 0.7 0.4|36 19 0.4 0.1 - 0.04 0.02 0.1 52 14 3 0
95|Lichi|Lichi|Nephelium Litchi|62 82.8 0.9 0.2 15.3 0.2 0.5|10 29 0.3 0.1 - 0.04 0.05 0.5 40 0 0 0
96|Lime|Lime|C.aurantifolia c.v.Khazi|36 89.4 0.6 0.1 7.3 0.6 0.6|15 15 0.3 0.1 - 0.02 0.02 0.1 30 12 1 0
97|Lime Sweet|Mitta|C.aurantifolia c.v.Mitta|29 90.2 0.6 0.6 8.0 0.5 0.4|29 16 0.3 0.1 - 0.04 0.03 0.2 47 9 2 0
98|Loquat|Khajur|Eriobotrya japonica|45 87.7 0.5 0.2 10.8 0.5 0.4|23 15 0.9 0.1 - 0.03 0.04 0.2 5 854 153 0
99|Mango Ripe|Aam|Mangifera indica|64 81.6 0.7 0.3 15.5 0.7 0.5|12 15 0.5 0.1 - 0.06 0.05 0.6 37 1280 389 0
100|Melon Musk|Sarda|Cucumis melo|29 92.0 0.7 0.2 5.4 0.4 0.6|20 16 0.9 0.1 - 0.04 0.03 0.6 30 1500 322 0
#F|Fruits|24
101|Melon water|Tarbuz|Citrullus vulgaris|23 93.3 0.4 0.1 5.5 0.2 0.3|6 9 0.2 0.1 - 0.03 0.03 0.2 6 180 37 0
102|Mulberry black|Shehtut|Morus nigra|76 80.8 1.4 1.0 15.4 0.9 0.7|52 32 2.7 0.1 - 0.04 0.08 0.7 29 0 3 0
103|Mandarin|Kinno|C.reticulata c.v. Kinno|44 86.7 0.7 0.2 11.6 0.6 0.4|23 20 0.5 0.2 18 0.63 0.05 0.3 25 800 98 0
104|Mandarin|Narangi|C.reticulata c.v. Narangi|46 87.5 0.8 0.2 10.0 0.4 0.3|28 19 0.4 0.3 18 0.06 0.03 0.3 35 1000 92 0
105|Orange Sweet|Malta|C.sinesis c.v. Malta|43 87.8 0.8 0.2 10.0 0.8 0.4|18 18 0.5 0.1 18 0.07 0.03 0.4 43 300 21 0
106|Peach|Aru|Prunus Persica|47 86.9 0.7 0.2 11.4 0.9 0.5|11 24 1.0 0.1 - 0.02 0.04 0.7 9 59 54 0
107|Pear|Nashpati|Pyrus communis|58 84.8 0.6 0.2 13.4 1.3 0.3|14 21 0.6 0.1 4 0.03 0.03 0.4 6 55 2 0
108|Persimmon|Amlok|Diospyros Kaki|68 80.7 0.8 0.3 17.0 1.1 0.5|17 22 0.4 0.1 - 0.04 0.05 0.4 21 2604 217 0
109|Pineapple|Ananos|Ananas Comosus|45 87.4 0.7 0.2 11.0 0.5 0.4|15 16 0.7 0.1 - 0.06 0.03 0.3 25 18 2 0
110|Plum|Alucha|Prunus domestica|51 84.9 0.7 0.3 13.4 0.5 0.3|12 16 0.6 0.1 - 0.03 0.04 0.4 10 126 32 0
111|Pomegranate|Anar|Punica granatum|66 81.1 1.0 0.4 16.4 2.3 0.5|15 28 0.8 0.1 - 0.06 0.05 0.4 13 19 0 0
112|Papaya ripe|Papita|Carica Papaya|43 87.4 0.4 0.3 11.2 0.6 0.3|20 18 0.4 0.1 - 0.03 0.04 0.3 59 666 28 0
113|Phalsa|Falsa|Grewia asiatic|78 77.8 1.6 0.5 17.9 1.2 1.1|45 39 3.2 - - 0.06 0.00 0.3 22 418 0 0
114|Straw-berry||Fragaria Spp.|35 90.2 0.7 0.4 7.8 1.4 0.4|26 32 0.9 0.13 - 0.04 0.04 0.3 46 40 533 0
115|Zizyphus|Desi Ber|Zizyphus jujuba|79 74.8 1.6 0.4 22.4 1.1 0.7|28 31 2.4 0.2 - 0.02 0.04 0.7 66 20 15 0
116|Zizyphus|Sova Ber|Zizyphus jujuba|67 82.2 1.2 0.3 15.3 0.5 0.6|12 11 2.5 0.1 - 0.02 0.04 0.7 76 21 0 0
#G|Nuts and Dry Fruits|26
117|Almond|Badam|Prunus amygdalus|613 4.3 18.3 55.0 19.3 2.6 2.8|263 467 4.5 3.4 17 0.25 0.60 4.5 0 0 1 0
118|Anise|Sonf|Foeniculum vulgare|345 2.1 17.4 3.5 59.6 13.6 3.8|1180 330 3.6 5.3 - 0 0 0 0 0 31 0
119|Walnut|Akhrot|Juglans regia|654 3.3 17.5 63.4 13.2 1.9 1.9|94 334 2.5 3.1 - 0.45 0.09 2.4 4 0 4 0
120|Betal Nut|Sipari|Areca catechu|390 11.2 4.8 10.4 65.9 13.3 1.4|293 103 4.2 - - 0.21 0.40 1.3 0 0 0 0
121|Cashew Nut|Kaju|Anacardium occidentale|528 4.7 20.3 43.7 28.4 1.3 2.5|37 442 3.3 5.6 - 0.46 0.24 1.9 1 40 0 0
122|Coconut|Kopra|Cocos nucifera|321 49.9 3.1 29.2 16.4 3.0 0.9|24 129 2.0 1.1 - 0.07 0.03 0.6 3 0 0 0
123|Chilgoza roasted|Chilgoza|Pinus gerardiana|572 4.7 17.3 40.0 35.2 1.0 2.4|100 375 3.1 - - 0.32 0.30 3.6 0 0 0 0
124|Pistachio|Pista|Pistacia vera|590 4.2 22.5 55.7 14.1 1.7 2.6|130 420 6.0 2.2 - 0.70 0.19 1.6 0 26 55 0
125|Popy seed|Khash-khash|Papaver somniferum|452 4.7 14.2 2.0 76.8 1.8 5.7|969 638 5.8 6.2 - 0.88 0.00 0.9 0 0 0 0
126|Peanut|Mongphali|Pyrus communis|552 4.5 25.0 44.1 23.1 2.5 2.5|70 362 2.6 1.8 - 0.82 0.21 14.8 0 37 0 0
127|Sesame seed|Till|Sesamum indicum|580 5.9 19.2 51.6 17.0 3.5 3.1|694 429 16.9 7.8 - 0.77 0.41 5.3 0 60 1 0
128|Raisin|Kish Mish|Vitis Vinifera|312 16.8 3.1 0.8 77.1 0.7 2.0|41 78 4.1 0.3 - - 0.08 0.5 1 0 1 0
#H|Dairy Products|28
129|Butter Milk|Lassi||31 93.9 0.8 1.2 0.6 0 0.2|30 30 0.8 0.4 - 0.04 0 0 0 0 8 4
130|Curd|Dahi||52 90.1 2.9 3.1 3.3 0 0.7|130 95 0.3 - - 0.05 0.16 0.1 0 0 0 0
131|Cheese|Paneer||35 42.4 22.4 26.7 4.2 0 4.3|545 300 2.0 3.1 27 0.05 0.40 0.3 0 400 278 105
132|Cream|Balai||361 56.4 2.3 38.9 2.2 0 0.6|60 50 0.1 - 7 0.03 0.14 0.1 1 144 252 37
133|Milk Buffalo Fluid whole|||105 82.6 4.5 7.8 4.4 0 0.8|173 103 0.2 0.2 - 0.05 0.12 0.1 1 26 53 19
134|Milk Cow fluid whole|||66 87.4 3.3 3.9 4.6 0 0.7|120 87 0.3 0.2 11 0.04 0.16 0.2 1 28 44 14
135|Milk Goat fluid whole|||70 86.6 3.4 3.8 7.1 0 0.7|150 120 0.1 0.4 - 0.04 0.12 0.3 1 0 56 11
136|Milk Human fluid whole|||62 86.9 1.3 3.9 7.2 0 0.2|32 19 0.2 0.2 - 0.02 0.05 0.2 5 0 64 14
137|Milk Cow Dried skimmed|||331 3.4 36.4 1.1 52.0 0 6.9|1272 1017 1.4 4.1 7 0.37 1.80 1.0 7 0 8 20
138|Milk cow Dried whole|||466 3.7 25.2 25.1 37.2 0 5.9|938 739 0.6 3.3 - 0.28 1.36 0.9 7 0 280 97
139|Yogurt|||71 83.5 3.5 1.2 5.3 0 0.9|166 142 0.4 0.6 - 0.03 0.14 0.1 0 5 30 13
140|Ice Cream|||148 67.3 3.9 4.5 22.0 0 0.8|122 105 0.1 0.7 - 0.04 0.19 0.1 1 23 117 59
#I|Meat and Meat Products|30
141|Beef|Gai Ka Ghost|Bos-taurus|244 62.9 17.6 18.6 0 0 0.9|12 161 2.4 1.0 - 0.06 0.23 4.4 0 621 0 99
142|Beef Liver|Kalajee|Bos-taurus|136 70.5 19.1 3.4 5.3 0 1.3|6 322 7.4 3.9 150 0.31 1.59 12.1 32 2600 12301 354
143|Beef Kidney|Gurday|Bos-taurus|125 77.2 14.8 5.3 1.5 0 1.2|13 206 6.7 1.9 - 0.32 1.90 6.3 14 0 264 285
144|Beef heart|Dil|Bos-taurus|112 77.6 15.9 4.4 1.3 0 1.1|6 164 4.3 2.4 - 0.41 0.32 6.7 3 8 0 140
145|Buffalo meat|Bains ka Ghost|Babalus Buffelus|123 76.4 19.0 3.2 2.0 0 1.1|12 188 3 1.9 - 0.07 0.35 4.1 0 0 0 46
146|Chicken meat|Murghi Ghost|Gallus domesticus|187 68.7 18.8 17.6 0 0 1.1|15 187 1.9 1.5 67 0.08 0.16 7.6 0 42 16 70
147|Duck Meat|Batak Ghost|Anas-boschas domesticus|326 56.3 16.0 27.7 0 0 0.9|14 181 1.6 1.9 - 0.09 0.22 5.5 0 0 24 77
148|Goat meat|Bakri Ghost|Capra hirsus|164 71.5 19.6 11.2 0.1 0 1.3|10 163 2.2 4.5 - 0.16 0.18 4.5 0 0 0 84
149|Goat Liver|Kalajee|Capra hirsus|152 69.7 19.2 8.3 3.4 0 1.4|8 395 5.8 - - 0.42 3.30 18 47 2850 4091 350
150|Goat Kidney|Gurday|Capra hirsus|104 77.6 18.0 2.8 0.2 0 1.2|18 264 6.4 - - 0.45 1.60 8 7 0 0 0
151|Goat Heart|Dil|Capra hirsus|126 78.8 11.0 8.3 1.8 0 0.6|10 100 4.2 - - 1.50 2.01 22.7 8 0 0 0
152|Sheep meat|Domba Ghost||175 69.5 17.5 7.7 1.0 0 1.2|7 171 2.2 - - 0.13 0.19 4.5 0 0 0 98
153|Pigeon meat|Kabootar Ghost|Clumba domesticus|171 66.8 23.2 8.5 0 0 1.2|12 290 3.4 2.7 - 0.11 0.28 5.3 0 0 28 90
154|Crab|Kaikra|Portunus Pelagicus|88 77.7 16.7 1.7 1.4 0 2.1|116 168 1.8 3.5 33 0.08 0.03 0.2 0 45 2 78
#J|Fish|32
155|Fish (Roa)|Muchli|Labeo rohita|101 75.8 19.0 2.2 2.9 0 2|105 90 1.1 1.3 - 0.05 0.07 0.7 0 22 0 60
156|Fish (Promfret)|Muchli|Labeo rohita|87 77.9 18.9 1.4 1.8 0 1.5|150 225 0.9 1.2 - 0.10 0.15 2.6 0 20 0 0
157|Fish (Khaga)|Muchli|Labeo rohita|104 76.1 19.7 1.8 1.1 0 1.3|40 80 0.2 1.1 - 0.04 0.10 2.2 0 30 0 0
158|Fish (Shanghara)|Muchli|Labeo rohita|132 72.4 21.2 3.4 1.8 0 1|36 75 0.9 1.0 - 0.08 0.12 1.8 0 40 0 0
159|Fish (Soal)|Muchli|Ophiocophalus-striatus|117 74.5 20.1 2.9 2.2 0 1.5|88 120 0.7 1.3 24 0.12 0.08 2.0 0 20 0 50
160|Fish (Surmai)|Muchli|Cybiuom Commersonii|103 74.4 21.0 2.2 1.8 0 1.5|92 165 1.8 1.2 - 0.13 0.20 0.8 3 30 26 0
161|Lobster|Jhenga|Palaemon Spp|91 78.2 18.5 1.3 0.9 0 1.5|60 214 1.0 3.0 9 0.01 0.80 3.0 2 0 28 95
162|Prawn|Jhenga|Penaeus Spp|96 79.5 16.5 1.3 1.1 1.1 1.5|120 217 1.0 1.3 - 0.03 0.80 3.0 0 0 11 0
163|Shrimp|Jhenga|Palaemonidae|102 78.1 17.0 1.0 0 0 1.5|257 267 1.6 1.2 - 0.85 0.12 2.2 1 0 18 147
#K|Eggs|34
164|Chicken egg white (Raw)|||50 87.8 10.5 0.1 1.4 0 0.6|09 11 0.4 0.01 - 0.01 0.30 0.1 0 0 0 0
165|Chicken egg Yolk (Raw)|||350 51.4 16.1 31.0 0.5 0 1.8|150 538 6.5 3.1 - 0.23 0.42 0.1 0 626 584 1281
166|Chicken egg whole (Raw)|||155 72.2 12.2 11.2 0.8 0 1.0|54 210 2.7 1.1 - 0.10 0.29 0.1 0 224 191 425
167|Chicken egg Boiled|||163 74.3 12.8 11.7 0.8 0 0.0|63 227 3.2 1.1 - 0.10 0.37 0.1 0 0 168 424
168|Duck egg white Raw|||53 87.1 10.5 0.1 1.6 0 0.7|05 07 0.0 1.4 - 0.00 0.00 0.2 0 0 0 0
169|Duck egg yolk raw|||365 47.9 13.4 32.1 4.8 0 1.8|145 326 5.0 3.2 - 0.51 0.91 0.2 0 695 1992 0
170|Duck egg whole (Raw)|||183 68.0 12.8 13.5 4.3 0 1.2|56 204 2.9 1.4 - 0.15 0.35 0.2 0 198 420 884
171|Duck egg boiled|||193 71.3 13.2 14.2 0.7 0 0.0|63 220 3.6 1.2 - 0.13 0.34 0.2 0 0 467 0
#L|Fats and Oils|36
172|Butter|||721 16.5 0.8 80.6 1.1 0 0.5|25 22 0.2 0.1 26 0.01 0.12 0.1 0 480 754 219
173|Ghee|||874 0.5 0.3 99.1 0.0 0 0.1|2 3 0.0 - - 0.00 0.00 0.0 0 450 576 0
174|Ghee (buffalo)|||900 0.2 0.2 99.5 0.0 0 0.1|0 0 0.0 - - 0.00 0.00 0.0 0 570 590 80
175|Lard (Raw)|||899 0.0 0.2 99.9 0.0 0 0|0 0 0.0 0.1 - 0.00 0.00 0.0 0 0 0 95
176|Dalda (Hydrogenated oil)|||892 0.0 0.0 100.0 0.0 0 0|0 0 0.0 - - 0.00 0.00 0.0 0 0 0 0
177|Corn Oil|||900 0.0 0.0 100.0 0.0 0 0|0 0 0.0 0.0 - 0.00 0.00 0.0 0 0 0 0
178|Soybean oil|||887 0.1 0.0 99.9 0.0 0 0|0 0 0 0.02 - 0 0 0.0 0 0 0 0
179|Sunflower oil|||900 0.0 0.0 100.0 0.0 0 0|0 0 0 - - 0 0 0.0 0 0 0 0
180|Coconut oil|||884 0.0 0.0 99.9 0.0 0 0|2 3 0 0 - 0 0 0.0 0 0 0 0
181|Cotton oil|||882 0.0 0.0 100.0 0.0 0 0|0 0 0 0 - 0 0 0.0 0 0 0 0
182|Olive Oil|||900 0.0 0.0 99.9 0.0 0 0|0 0 0 0.1 - 0 0 0.0 0 0 0 0
183|Groundnut oil|||882 0.0 0.0 100.0 0.0 0 0|0 0 0 0 - 0 0 0.0 0 0 0 0
184|Sesame oil|||886 0.1 0.2 99.9 0.1 0 0|10 5 0.1 0 - 0.01 0.07 0.1 0 0 0 0
#M|Sugars, Sweets and Beverages|38
185|Sugar white|||390 0.4 0.0 0.0 99.5 0.0 0.1|6 1 0.6 0.0 2 0 0 0 0 0 0 0
186|Sugar Brown|||371 2.7 0.0 0.0 95.8 0.0 1.5|80 30 2.8 2.9 2 0.01 0.03 0.2 0 0 0 0
187|Gur|||310 5.9 0.2 0.0 90.1 0.0 3.6|45 40 3.1 0.0 2 0 0 0 3 0 0 0
188|Honey|||310 14.8 0.3 0.2 81.5 0.1 0.2|6 11 0.9 0.4 - 0.01 0.04 0.2 0 0 0 0
189|Barfi|||384 3.4 1.5 0.8 92.2 2.5 0.9|76 15 1.7 0.2 - 0 0 0 0 0 0 0
190|Jaleebe|||395 10.8 0.8 9.8 77.6 1.2 0.4|70 14 1.6 0.0 - 0 0 0 0 0 0 0
191|Koa (whole buffalo milk)|||401 35.6 14.6 31.2 15.5 0.0 3.1|650 420 5.8 - - 0 0 0 0 0 0 0
192|Halwa Sohen|||481 2.4 0.3 19.9 76.3 7.9 0.1|8 7 1.0 - - 0 0 0 0 0 0 0
193|Carbonated beverages Pepsi, Coke, 7-UP|||39 90.2 0.0 0.0 9.8 0.0 0.0|0 0 0.0 0.01 3 0 0 0.0 0 0 0 0
194|Lemon Juice|||43 89.4 0.3 0.0 10.0 0.0 0.3|6 18 0.1 0.1 - 0.02 0 0.1 5 0 2 0
195|Mango Juice|||74 85.5 0.4 0.4 12.8 0.5 0.4|14 16 1.3 0.2 - 0.08 0.06 0.5 0 0 0 0
196|Cofee Instant (Dry powder)|||134 2.6 0.0 0.0 35.0 0.0 9.7|179 383 5.6 0.4 - 0.00 0.21 30.6 0 0 0 0
197|Black Tea leaves dried|||292 8.5 22.4 2.4 59.0 8.4 5.0|319 327 24.3 3.2 - 0.06 0.78 7.3 9 2700 0 0
198|Green Tea Leaves dried|||300 7.6 26.3 4.8 52.1 8.9 4.7|243 413 18.9 0.03 - 0.37 1.30 4.9 230 8400 0 0
"""

# Extra search words (modern spellings, Roman Urdu, common names). Not from the book.
ALIASES = {
    1: "jau", 2: "maize makki corn flour cornmeal", 4: "maize makai makki ki roti", 5: "bajra", 6: "oats jai",
    8: "rice white raw uncooked chawal", 9: "boiled cooked plain white rice chawal", 10: "fried rice chawal",
    11: "chira poha", 12: "jowar jawar", 13: "jowar roti", 14: "seviyan sewaiyan",
    15: "wheat flour whole aata gandum", 16: "white flour maida all purpose", 17: "semolina sooji suji rava",
    18: "naan nan bread", 19: "roti chapati chapatti flatbread phulka", 20: "paratha parata", 21: "poori puri",
    22: "bread white loaf slice double roti toast", 23: "biscuits cookies",
    24: "fava beans lobia", 25: "fava beans lobia", 26: "gram chana chickpeas garbanzo", 27: "gram chana chickpeas garbanzo chole",
    28: "cowpea black eyed peas", 29: "cowpea black eyed peas", 30: "rajma red beans", 31: "rajma red beans",
    32: "masoor dal daal lentils", 33: "masoor dal daal lentils", 34: "moong dal daal", 35: "moong dal daal",
    36: "urad mash dal daal black gram", 37: "urad mash dal daal black gram", 38: "toor arhar dal daal",
    39: "toor arhar dal daal", 40: "peas matar green peas dry", 41: "peas matar green peas boiled",
    42: "soya soyabean", 43: "sunflower seeds surajmukhi",
    44: "ridge gourd sponge gourd luffa turai", 45: "lauki ghiya", 46: "bitter melon", 47: "brinjal eggplant aubergine",
    48: "gobi phool gobhi", 49: "kheera", 50: "patta gobhi band gobi", 51: "purslane", 52: "okra ladyfinger bhindi",
    53: "salad leaves salad patta", 54: "kachnar", 55: "sarson ka saag mustard greens", 56: "mungra radish pods",
    57: "pudina", 58: "mushrooms", 59: "capsicum bell pepper shimla mirch", 60: "chilli chili red green hot mirch",
    61: "petha kaddu", 63: "tomatoes timatar", 64: "round gourd apple gourd",
    65: "beetroot chukandar", 66: "carrot gajar", 67: "taro arbi", 68: "lehsan", 69: "adrak", 70: "onions pyaz piyaz",
    71: "potatoes aloo", 72: "radish mooli", 73: "shaljam",
    74: "carom ajwain", 75: "cardamom elaichi ilaichi", 76: "darchini dalchini", 77: "zeera jeera", 78: "licorice mulethi",
    79: "cloves laung", 80: "haldi", 81: "coriander seed dhaniya", 82: "black pepper kali mirch",
    83: "apples saib", 84: "apricots", 85: "bananas", 86: "blackberry", 87: "date dry khajoor chuhara",
    88: "date fresh khajoor", 89: "anjeer", 90: "black blue grapes", 91: "green grapes", 92: "amrood",
    93: "jamun java plum", 94: "lemons nimbu", 95: "lychee litchi", 97: "sweet lime mosambi musambi",
    98: "lokat", 99: "mangoes aam", 100: "muskmelon sarda garma kharbooza", 101: "watermelon tarbooz",
    102: "shahtoot", 103: "kinnow kinno orange", 104: "tangerine orange", 105: "orange malta", 106: "aaru aaroo",
    108: "japani phal", 109: "ananas", 110: "plums aloo bukhara", 113: "falsa grewia", 114: "strawberry strawberries",
    115: "jujube ber", 116: "jujube ber",
    117: "almonds badaam", 118: "fennel saunf", 119: "walnuts akhrot", 120: "betel supari chalia areca",
    121: "cashews", 122: "nariyal", 123: "pine nuts chilghoza", 124: "pistachios", 125: "poppy seeds khashkhash",
    126: "peanuts groundnut groundnuts moongphali", 127: "sesame til", 128: "raisins kishmish",
    129: "buttermilk", 130: "dahi", 131: "paneer cottage cheese", 132: "malai balai", 133: "buffalo milk bhains doodh",
    134: "cow milk gaye doodh", 135: "goat milk bakri doodh", 136: "breast milk mother human", 137: "skimmed milk powder",
    138: "whole milk powder dry milk", 139: "yoghurt dahi", 140: "icecream",
    141: "cow meat gosht", 142: "kaleji", 143: "gurda gurday", 145: "bhains gosht", 146: "murghi poultry", 147: "batakh",
    148: "mutton bakra chevon", 149: "kaleji mutton liver", 150: "gurda mutton kidney", 151: "mutton heart",
    152: "lamb mutton dumba", 153: "kabutar", 154: "kekra",
    155: "rohu machli", 156: "pomfret paplet machli", 157: "khagga machli", 158: "singhara singhari machli",
    159: "saul snakehead machli", 160: "king mackerel seer machli", 161: "lobsters", 162: "prawns jheenga",
    163: "shrimps jheenga",
    164: "albumen egg anda safedi", 165: "yolk egg anda zardi", 166: "eggs whole raw anda", 167: "boiled eggs hard anda",
    170: "duck eggs anda", 171: "duck eggs boiled anda",
    172: "makhan", 173: "desi ghee clarified butter", 175: "pork fat", 176: "vanaspati banaspati hydrogenated ghee",
    177: "maize oil", 181: "cottonseed oil banola", 183: "peanut oil", 184: "til oil",
    185: "cheeni chini white sugar", 186: "shakkar brown sugar", 187: "jaggery gurr", 188: "shehad", 189: "burfi",
    190: "jalebi", 191: "khoya mawa", 192: "sohan halwa", 193: "soft drink soda cola pepsi coke sprite 7up",
    194: "nimbu pani lemonade", 196: "coffee", 197: "chai patti tea", 198: "sabz chai qehwa kahwa tea",
}

# Cells that look like misprints in the book. Values are kept as printed and flagged.
# {Sr: [(nutrient or None, note)]}
SUSPECT = {
    52: [("vitamin_a", "printed as 70830 RE, implausible next to 52 mcg beta-carotene; probable misprint")],
    80: [("thiamin", "printed as 16.8 mg, the same figure as iron in this row; probable misprint")],
    98: [(None, "Urdu name is printed as 'Khajur' (dates); loquat is 'Lokat'")],
    103: [("thiamin", "printed as 0.63 mg, about 10 times the other citrus fruits (0.02-0.07); possible misprint of 0.06")],
    126: [(None, "scientific name is printed as 'Pyrus communis' (pear); peanut is Arachis hypogaea")],
    156: [(None, "the book prints a ditto mark under Labeo rohita for this fish")],
    157: [(None, "the book prints a ditto mark under Labeo rohita for this fish")],
    158: [(None, "the book prints a ditto mark under Labeo rohita for this fish")],
}

# ----------------------------------------------------------------------------
# 3. DATA: 17 traditional dishes and 9 weaning / supplementary mixes
# ----------------------------------------------------------------------------
DISH_KEYS = ["energy", "moisture", "protein", "fat", "carbohydrate", "fibre", "ash", "calcium", "iron", "vitamin_c"]
MIX_KEYS = ["energy", "protein", "fat", "calcium", "phosphorus", "iron"]

# no | name | search words | nutrient page | recipe page | values | ingredients | method
DISH_DATA = """
1|Chapati (traditional dish)|roti flatbread|48|54|282 31.0 9.7 2.0 54.7 1.0 1.6 0.5 0.2 0.9|wheat flour 200 g (1 cup); iodized salt 12 g (1/2 tsp); water as needed|Mix salt into flour and knead with water to a soft dough. Rest 5-10 min. Shape into balls, press into round flat breads, bake on an iron plate over medium flame.
2|Daal Masoor Curry|masur lentil curry dal|49|54|96 75.1 5.2 2.5 12.6 1.0 1.2 0.8 1.1 3.0|lentil (daal masur) 250 g (1 cup); ghee/oil 40 g (4 tbsp); crushed garlic 3 g (3 cloves); iodized salt 4 g; red chilli powder 2 g; turmeric 1 g; cumin seeds 2 g; water 1000-1200 ml|Soak lentils in 2 cups water for 1 hour. Add spices and the rest of the water, cook until tender, stir well. Brown garlic in oil, add cumin seeds, pour over the lentils. Serve with rice or chapati.
3|Alu Ghosht (Potato Meat Curry)|aloo gosht beef potato salan|49|54|120 73.0 7.0 4.0 13.0 2.0 1.0 1.1 0.5 1.4|beef 250 g; ghee/oil 50 g (5 tbsp); potatoes 200 g (2 medium); onion 100 g; tomato 100 g; garlic 5 g; ginger 2 g; coriander leaves 2 g; iodized salt 4 g; red chilli powder 2 g; coriander powder 4 g; garam masala 2 g; water 1200-1500 ml|Fry onion, garlic and ginger in oil. Add meat, tomatoes, spices and 2 cups water; cook until meat is almost tender. Add potatoes and remaining water, cook until potatoes are tender and gravy thickens. Top with garam masala and coriander leaves.
4|Kalool (Kidney Bean Curry)|lobia rajma beans salan|49|55|162 58.0 11.7 1.5 24.3 2.5 2.0 1.0 0.8 2.1|red kidney beans 500 g (2 cups); onion 100 g; garlic 5 g; tomatoes 150 g; ghee/oil 40 g (4 tbsp); coriander leaves 4 g; iodized salt 4 g; red chilli powder 4 g; coriander powder 4 g; baking soda 4 g; water 1200-1500 ml|Soak beans in water with soda for 2 hours, then boil until tender. Fry onion and garlic, add tomatoes and spices, cook until tomatoes soften. Add beans, cook 5-10 min, top with coriander leaves.
5|Kofta (Meat Balls)|meatball curry beef mince|49|55|152 65.0 13.5 4.0 14.5 0.0 3.0 1.1 1.0 0.3|kofta: minced beef 250 g, onion 100 g, green chillies 15 g, ginger 2 g, iodized salt 2 g, chilli powder 2 g, garam masala 2 g, chickpea powder 8 g, poppy seed powder 2 g; curry: ghee/oil 50 g, onion 100 g, tomato 100 g, garlic 5 g, ginger 2 g, coriander 2 g, iodized salt 2 g, red chilli powder 2 g, turmeric 1 g, coriander (spice) 4 g, garam masala 2 g, water 1000-1200 ml|Chop kofta ingredients in an electric chopper 4-5 min and shape into small balls. For the curry fry onion, garlic and ginger, add spices and tomatoes with 1/2 cup water, cook until tender. Add meat balls, cook 1/2 hour. Top with garam masala and coriander leaves.
6|Pulao Gosht (Rice with Beef)|pilau pilaf yakhni|50|56|179 62.0 11.0 6.0 18.9 1.1 1.0 1.0 0.3 0.0|beef 250 g; rice 400 g (3 cups); ghee/oil 50 g (5 tbsp); onion 100 g; garlic 5 g; ginger 2 g; tomato 100 g; iodized salt 4 g; red chilli powder 2 g; garam masala 2 g; water 1500-2000 ml|Boil meat with water, salt and garlic until nearly tender; set the meat aside and keep the soup. Brown onions, add ginger, tomatoes, meat and spices and fry well. Add rice and soup, cook until the water is absorbed and rice is done.
7|Shami Kabab|beef chana dal patties kebab|50|56|137 68.0 10.2 3.0 16.3 0.0 2.5 1.0 0.9 0.4|minced beef 500 g; daal channa 250 g (1 cup); onion 100 g; garlic 8 g; ginger 10 g; ghee/oil 40 g (4 tbsp); eggs 2; iodized salt 8 g; red chilli powder 6 g; coriander powder 8 g; garam masala 4 g; water 1000 ml|Boil mince, daal channa, onion, ginger and garlic with spices until tender and dry. Chop 4-5 min in an electric chopper, shape into small round cakes, dip in beaten egg and fry until brown.
8|Chapal Kabab|chapli kebab peshawari beef|50|57|134 74.0 5.0 6.5 12.8 1.5 1.3 0.3 1.5 0.2|minced beef 250 g; onion 150 g; green chillies 20 g; ghee/oil 40 g (4 tbsp); eggs 2; iodized salt 4 g; red chilli powder 4 g; coriander powder 4 g; garam masala 2 g|Mix all ingredients into the mince, shape into medium round cakes and fry well in oil.
9|Chicken Curry|murgh salan murghi|50|57|167 68.0 9.8 8.5 11.7 0.0 1.0 3.0 0.5 0.0|chicken 500 g; ghee/oil 100 g (10 tbsp); onion 200 g; tomatoes 200 g; garlic 10 g; ginger 5 g; iodized salt 4 g; red chilli powder 4 g; coriander powder 4 g; turmeric 1 g; garam masala 2 g; water 500 ml|Fry chicken and set aside. In the same oil fry onion, ginger and garlic; add spices and tomatoes and fry to a paste. Add chicken, cook until almost tender, add water and simmer 10 min. Finish with garam masala and coriander leaves.
10|Haleem|daleem wheat lentil meat|51|58|156 62.4 10.2 2.0 23.2 1.0 1.0 31.0 1.2 8.6|boneless beef 1000 g; mung, masur, channa and mash daal 125 g each; crushed wheat (dalia) 125 g; crushed oats 125 g; rice 50 g; ghee/oil 80 g; onion 150 g; tomatoes 150 g; garlic 10 g; ginger 10 g; mint leaves 8 g; lemons 2; iodized salt 8 g; red chilli powder 6 g; coriander powder 8 g; turmeric 2 g; garam masala 4 g; water 500 ml|Boil all daals until tender, mash and set aside. Fry 1 onion and garlic in half the oil, add meat, tomatoes, water and spices, cook until tender. Add mashed daals and mash again with the meat. Fry the remaining onions and pour over. Garnish with mint and lemon.
11|Machli (Fried Fish)|machlee fish fry|51|58|237 58.0 23.7 14.2 1.8 0.3 1.1 42.0 1.5 0.2|cleaned fish in pieces 500 g; ghee/oil 80 g (8 tbsp); garlic 15 g; iodized salt 4 g; red chilli powder 2 g; coriander powder 4 g; garam masala 2 g; ajwain 1 g; vinegar 40 ml|Salt the fish, leave 1 hour, wash thoroughly. Mix spices with garlic and vinegar, coat the fish, fry in hot oil until brown.
12|Sajji (Roasted Meat)|balochi lamb leg roast|51|59|157 60.5 17.2 6.6 1.5 0.0 1.2 15.0 1.8 0.0|lamb leg 500 g; iodized salt 12 g (3 tsp); ghee/oil 40 g (4 tbsp)|Salt the lamb leg and pierce it with a rod. Arrange around a coal fire, rubbing oil on from time to time, until well done.
13|Biryani (Rice with Meat)|biriyani chicken rice|51|59|197 57.6 9.1 6.7 23.8 0.8 1.2 52.0 0.9 3.6|chicken 250 g; rice 200 g (2 cups); onion 100 g; tomato 100 g; garlic 5 g; potato 80 g; ghee/oil 50 g (5 tbsp); iodized salt 4 g; red chilli powder 2 g; coriander powder 4 g; turmeric 1 g; garam masala 4 g; water 2000 ml|Fry onion and garlic, add spices, meat and tomatoes and cook well. Add 2 cups water and potatoes, cook until tender, set aside. Half-cook the rice and strain. Mix rice and meat, cook over low heat 30 min.
14|Halwa Suji|semolina halwa sooji sweet|52|59|337 21.0 2.9 12.0 52.1 12.0 0.2 0.7 0.1 0.0|semolina (suji) 150 g; ghee 100 g (10 tbsp); sugar 120 g (12 tbsp); cardamom 4 g; water 500 ml|Fry cardamom in ghee, add semolina and fry until golden brown. Add sugar and fry well. Add hot water and simmer 15-20 min.
15|Zarda (Sweet Rice)|meethe chawal sweet|52|59|246 43.0 4.5 4.0 46.5 0.5 1.5 0.4 0.5 0.3|rice 250 g (2 cups); sugar 200 g (1 1/2 cups); ghee/oil 50 g (5 tbsp); cardamom 2 g; almonds and pistachio 50 g; orange food colour 1 g; water 1000 ml|Boil rice with the colour until half done and strain. Fry cardamom in oil, add sugar and a little water. Add rice, simmer on low flame 10-15 min. Top with almonds and pistachio.
16|Kheer (Rice Pudding)|milk rice sweet dessert|52|60|125 72.2 3.6 2.7 18.2 0.2 1.1 137 0.2 1.7|whole milk 500 ml (2 cups); cream 125 g; sugar 125 g; rice 100 g; cardamom 2 g; almond and pistachio 20 g; water 500 ml|Boil rice in water and mash it. Add milk and cream, cook until creamy. Add sugar and cook well. Add cardamom, almonds and pistachio. Chill and serve.
17|Halwa Gajjar|gajar halwa carrot sweet|52|60|410 22.6 5.1 24.2 42.0 2.1 1.8 150 1.1 2.0|shredded red carrots 500 g; sugar 250 g (1 cup); ghee 250 g; milk 1000 ml (4 cups); cardamom 2 g; almond and pistachio 20 g|Boil carrots with milk until the milk dries and carrots are tender. Add sugar and cook well. Add ghee and cardamom, cook until the mixture leaves the ghee. Add almonds and pistachio.
"""

# no | name | search words | page | values | ingredients | method
MIX_DATA = """
1|Kitchri (weaning food)|khichri khichdi rice mung infant baby|42|300 11.4 5.2 120 500 6|rice 60 g; dal mung 30 g; iodized salt to taste; fat/oil fortified with vitamin A 5 g|Wash rice and dal, soak 1/2 hour. Cook with one cup water and salt on medium flame 20-25 min until soft. Mash, add one teaspoon hot oil, serve warm.
2|Rice Kheer (weaning food)|infant baby milk rice|43|220 5.2 3.0 150 180 3|rice 30 g; milk 120 ml; sugar 5 g|Wash rice and soak 1/2 hour. Cook with 1/2 cup water on medium flame 20-25 min until soft, mash. Add sugar and milk, cook 10 min more until creamy. Serve warm.
3|Feerni (weaning food)|firni suji semolina infant baby|43|200 5.2 3.0 150 250 3|wheat flour-suji (semolina) 20 g; milk 120 ml; sugar 5 g|Dry-fry suji until brown. Add milk and sugar, cook on medium flame 10-15 min until soft and creamy. Serve warm.
4|Wheat Dalia (weaning food)|daliya porridge shredded wheat infant baby|44|400 8.4 6.0 300 380 2|dalia (shredded wheat) 20 g; milk 120 ml; sugar 5 g; water 200 ml|Clean dalia and soak 1/2 hour. Cook with 1 cup water on low flame 15-20 min until tender. Add milk and sugar, serve warm.
5|Banana Kheer (weaning food)|infant baby kela|44|200 3.0 2.8 160 140 1.5|banana 80 g; milk 120 ml; sugar 5 g|Mash the peeled banana, add boiled milk and sugar, mix to a creamy consistency.
6|Supplementary Food Mix Recipe 1 (wheat and roasted channa)|child panjiri chickpea|45|460 10.4 12.0 52 160 4|wheat flour 30 g; roasted channa 30 g; fat/oil 10 g; gur, raw or refined sugar 30 g|Fry flour with oil until brown. Grind channa and sugar, mix with the flour.
7|Supplementary Food Mix Recipe 2 (wheat and groundnut)|child peanut|45|520 13.8 12.2 60 260 3|wheat flour 40 g; groundnuts 40 g; gur, raw or refined sugar 20 g|Fry flour. Grind roasted groundnuts and sugar, mix with the flour.
8|Supplementary Food Mix Recipe 3 (dal channa and groundnut)|child peanut chickpea|46|610 16.4 15.8 100 200 4|dal channa 35 g; groundnut 35 g; gur, raw or refined sugar 30 g|Grind roasted dal channa, roasted groundnut and sugar, mix and serve.
9|Supplementary Food Mix Recipe 4 (wheat, groundnut and dal mung)|child peanut moong|46|440 14.1 11.7 65 170 3|wheat flour 30 g; groundnut 20 g; dal mung 20 g; gur, raw or refined sugar 30 g|Fry flour until brown. Roast dal mung and groundnuts separately, grind with sugar, mix with the flour.
"""

# ----------------------------------------------------------------------------
# 4. DATA: the other tables and a condensed version of the text
# ----------------------------------------------------------------------------
# (title, book page, search words, content)
TEXT_DATA = [
    ("About the book", "cover, v", "title author publisher who wrote published year edition acknowledgement funding",
     "Food Composition Table for Pakistan (Revised 2001). Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar; UNICEF Islamabad; Ministry of Planning and Development, Government of Pakistan. "
     "Author: Prof. Dr. Tajammal Hussain. Supervision: Dr. Mushtaq A. Khan (Planning and Development Division). Monitoring: Dr. Saba Mebrahtu (UNICEF). "
     "Analytical work and data analysis: Ms. Farzana Yasmeen and Mr. Javaid Iqbal. Assistance: Anwar Ali Shad, Samia Ikram, Momina Batool, Afsheen. Funded by UNICEF Islamabad."),
    ("Nutrition situation in Pakistan (preface)", "i", "malnutrition statistics anemia anaemia low birth weight iodine deficiency vitamin A deficiency women children prevalence",
     "Figures given in the preface (about the year 2000): 8 million malnourished children; one-third of pregnant women malnourished; one-fourth of newborns low birth weight; 34% of pregnant women severely underweight; "
     "48% of lactating women take in under 70% of recommended calories; vitamin A deficiency affects 30% of children (NWFP survey); over 70% of people in the Northern Areas suffer iodine deficiency disorders, and up to 40 million people nationally may be affected; iron deficiency anaemia is a serious problem in children and women of reproductive age."),
    ("Table 1: Desirable Dietary Pattern", "ii", "recommended diet pattern FAO share of calories cereals pulses sugar fats national intake comparison",
     "Share of calories (%) and grams per person per day. Columns: FAO (1988) recommendation | 1999 dietary intake in Pakistan | 2000 benchmark adopted for Pakistan.\n"
     "Cereals 40.0%, 240 g | 58.4%, 348 g | 52.0%, 314 g\nPulses 6.0%, 38 g | 2.4%, 14 g | 5.0%, 31 g\nAnimal products 20.0%, 200 g | 8.3%, 80 g | 15.0%, 148 g\n"
     "Added fats 10.0%, 23 g | 15.4%, 37 g | 10.0%, 23 g\nSugar 12.0%, 65 g | 11.6%, 66 g | 12.0%, 67 g\nVegetables and fruits 10.0%, 350 g | 3.1%, 108 g | 6.0%, 220 g\n"
     "Others 1.0%, 30 g | -, 2 g | -, -\nTotal: 2100 kcal and 71.5 g protein | 1900 kcal and 53.2 g protein | 2150 kcal and 66.8 g protein."),
    ("Table 2: Pakistani Food Basket (2100 kcal)", "ii", "food basket daily quantity grams balanced diet per person meal plan",
     "Grams per person per day for a 2100 kcal diet: wheat (atta) 300; rice 60; other cereals 15; pulses 30; meat products 40; dairy products 150; fats 30 (printed 'Fats Sugar'); sugar 50; fruits and vegetables 100."),
    ("Table 3: Recommended Daily Allowances for the Pakistani Population", "iii",
     "RDA daily requirement allowance how much per day need children men women pregnant lactating age energy protein iron iodine zinc vitamin A vitamin D",
     "Per day: weight kg | energy kcal (heading misprinted 'kg') | protein g | vitamin A RE | vitamin D ug | iron mg | iodine ug | zinc mg\n"
     "Children both sexes 0-1 y: 7.3 | 820 | 12 | 350 | 10 | 15 | 50 | 15\n1-3 y: 11.9 | 1250 | 23 | 400 | 10 | 20 | 90 | 15\n3-5 y: 15.9 | 1510 | 26 | 400 | 8.3 | 20 | 90 | 15\n"
     "5-7 y: 19.6 | 1710 | 30 | 400 | 4.2 | 20 | 90 | 15\n7-10 y: 25.9 | 1880 | 38 | 400 | 2.5 | 25 | 120 | 15\n"
     "Boys 10-12 y: 34.0 | 2170 | 50 | 500 | 2.5 | 35 | 120 | 15\nBoys 12-14 y: 43.2 | 2360 | 64 | 600 | 2.5 | 35 | 150 | 15\nBoys 14-16 y: 54.5 | 2620 | 75 | 600 | 2.5 | 30 | 150 | 15\nBoys 16-19 y: 63.6 | 2820 | 84 | 600 | 2.5 | 30 | 150 | 15\n"
     "Girls 10-12 y: 35.4 | 1925 | 52 | 500 | 2.5 | 30 | 120 | 15\nGirls 12-14 y: 44.2 | 2040 | 62 | 600 | 2.5 | 30 | 150 | 15\nGirls 14-16 y: 51.5 | 2135 | 69 | 550 | 2.5 | 20 | 150 | 15\nGirls 16-19 y: 54.6 | 2150 | 66 | 500 | 2.5 | 20 | 150 | 15\n"
     "Men, moderately active, average 25 y: 55.0 | 2550 | 0.57 g/kg | 750 | 2.5 | 20 | 150 | 15\nWomen, moderately active, childbearing age: 46.0 | 2160 | 0.52 g/kg | 750 | 2.5 | 30 | 150 | 20\n"
     "Pregnant: energy +350 | protein +10 | 750 | 10.0 | 40 | 200 | 20\nLactating: energy +350 | protein +26 | 1200 | 10.0 | 30 | 200 | 25\nSource printed in the book: Khan and Khan (1980)."),
    ("Growth chart (Figure 1)", "iv", "child growth monitoring weight curve WHO reference centile",
     "Figure 1 is a child growth chart (weight against age, birth to 5 years) from Khan and Khan (1980). The upper reference line is the WHO median for boys, the lower line is the 3rd centile for girls (European data). It is used to monitor and promote child growth."),
    ("Introduction", "1", "purpose why revised history 1985 1991 edition how many foods",
     "A first food composition table for Pakistan was developed in 1985 and reprinted in 1991; before that USA and FAO tables were used. The 2001 revision adds zinc, iodine, vitamin A, beta-carotene and cholesterol, plus weaning and supplementary mixes and 17 traditional dishes. It covers about 200 food commodities (198 numbered entries)."),
    ("Methodology: sampling and data sources", "2", "how data collected samples laboratory AOAC sampling method",
     "Data were compiled from analyses by laboratories in Pakistan and elsewhere, with variation between laboratories checked. Samples of each commodity were bought in various markets and mixed into a composite sample. Solids were powdered in a dry mill and kept in airtight bottles; liquids were homogenised; perishables were kept in a freezer. Mixes and dishes were prepared and analysed at NWFP Agricultural University, Peshawar, using AOAC (1994) standard methods."),
    ("Methodology: energy, moisture, protein, fat, fibre, ash, carbohydrate", "2-3", "how determined measured analysed proximate kjeldahl kjeltec soxtec calorimeter by difference",
     "Energy: adiabatic bomb calorimeter. Moisture: direct heating at 110 C in a precision oven. Protein: Kjeltec autoanalyser, nitrogen x conversion factor. Crude fat: Soxtec apparatus with petroleum ether (BP 40-60 C). Crude fibre: Fibertec system. Ash: ignition at 550-600 C. Carbohydrate: by difference, 100 - (moisture + protein + fat + ash + fibre)."),
    ("Methodology: minerals, vitamins and cholesterol", "3-4", "how determined measured analysed HPLC atomic absorption spectrophotometer iron zinc calcium iodine phosphorus thiamin riboflavin niacin vitamin C A cholesterol chromatography",
     "Phosphorus: Spectronic-20 colorimeter after acid digestion. Calcium, iron, zinc: Perkin Elmer atomic absorption spectrophotometer after nitric/perchloric digestion (422.7, 248.3 and 274.5 nm as printed). Iodine: spectrophotometric and ion selective electrode methods. Thiamin and riboflavin: fluorescence (AOAC 1994). "
     "Niacin: cyanogen bromide reaction, colorimeter at 470 nm. Vitamin C: 2,6-dichlorophenol-indophenol dye method. Vitamin A and beta-carotene: HPLC after extraction. Cholesterol: gas liquid chromatography at 220-250 C."),
    ("Weaning foods: background", "42", "infant baby when to start solid food breastfeeding age months protein energy malnutrition PEM",
     "The book reports protein-energy malnutrition as widely prevalent (56%) among children in Pakistan. It recommends introducing weaning food at about 4-6 months while breastfeeding continues up to 2 years, and notes that many mothers delay solids until 1 to 1.5 years. The mixes are for infants of about 6 months to 1 year and children of 2 to 6 years, made from low-cost local foods; cereals are combined with milk or legumes to improve protein quality. (These are statements from a 2001 book; current WHO advice is to start at about 6 months.)"),
    ("Traditional foods: background", "48", "traditional dishes popular culture curry list of dishes",
     "For 70-80% of people traditional foods are part of the daily diet. The 17 dishes analysed: chapati, daal masoor curry, alu ghosht, kalool (kidney bean curry), kofta, pulao gosht, shami kabab, chapal kabab, chicken curry, haleem, machli (fried fish), sajji, biryani, halwa suji, zarda, kheer, halwa gajjar."),
    ("Appendix 18: statistical comparison of 2001 with 1985", "61", "statistics paired t test significant difference change 1985 coefficient of variation mean SPSS",
     "Paired t-tests (SPSS and Excel). Cereals: mean energy fell from 324.52 (1985) to 320.91 kcal (2001), not significant (t = 0.89); CV 19.45 against 17.94. Energy changed significantly only in legumes (5% level) and nuts and dry fruits (10% level). Moisture changed highly significantly in roots and tubers and dairy. Protein changed in nuts and dry fruits and in eggs. "
     "Fat and carbohydrate changed in fruits and condiments; fat also in sweets. Fibre changed in cereals and condiments; ash in nuts and dry fruits. Calcium changed in vegetables and meat; phosphorus in condiments, nuts and meat; iron in fruits; thiamin in legumes; riboflavin in vegetables; niacin in vegetables and meat; vitamin C in nuts, dairy and fish; beta-carotene in none. "
     "Zinc, iodine, vitamin A and cholesterol could not be tested because they were not reported in 1985. Possible reasons given: varietal differences, different methods, estimation errors and the 16-year gap."),
    ("Bibliography (summary)", "64-68", "references cited sources literature studies authors",
     "The bibliography (pp. 64-68) lists 87 sources, including AOAC Methods of Analysis (1994); Khan and Chughtai's series 'Nutritive value of foodstuffs' (1954-1958); Gopalan et al., Nutritive value of Indian foods (1971); FAO Food Composition Table for the Near East (1982); USDA Agriculture Handbook No. 8; Pellett and Shadarevian, Middle East table (1970); "
     "Hussain, Food Composition Table for Pakistan (1990); NIH National Nutrition Survey 1985-87 (1988); WHO (1993, 1995). Full references are not stored in this app; see the printed pages."),
]

# ----------------------------------------------------------------------------
# 5. PARSE THE DATA INTO RECORDS
# ----------------------------------------------------------------------------
CATEGORIES = {}   # code -> name
RECORDS = []      # every searchable record (foods, dishes, mixes, text)


def num(x):
    """'12.5' -> 12.5, '-' or None -> None (not reported)."""
    return None if x in (None, "-") else float(x)


def clean(x):
    """Tidy a printed number for display: '09' -> '9'."""
    return re.sub(r"^0+(?=\d)", "", x)


def atwater(v):
    """Energy estimated from protein, fat and carbohydrate (4-9-4 kcal/g)."""
    p, f, c = (num(v.get(k)) for k in ("protein", "fat", "carbohydrate"))
    return None if None in (p, f, c) else 4 * p + 9 * f + 4 * c


def nutrient_line(v):
    parts = [f"{LABEL[k]} {clean(v[k])} {UNIT[k]}" for k in NKEYS if v.get(k) not in (None, "-")]
    missing = [LABEL[k] for k in NKEYS if v.get(k) == "-"]
    return "; ".join(parts) + (f". Not reported: {', '.join(missing)}" if missing else "")


def build_records():
    code = page = None
    for line in FOOD_DATA.strip().splitlines():
        if line.startswith("#"):
            code, cat, page = line[1:].split("|")
            CATEGORIES[code] = cat
            continue
        no, name, urdu, sci, prox, micro = line.split("|")
        no = int(no)
        values = dict(zip(NKEYS, prox.split() + micro.split()))
        notes = [(k, t) for k, t in SUSPECT.get(no, [])]
        est, printed = atwater(values), num(values["energy"])
        if abs(est - printed) > max(12, 0.2 * printed):
            notes.append(("energy", f"printed as {printed:g} kcal, but protein, fat and carbohydrate add up to about {est:.0f} kcal; check before use"))
        pages = f"{page}-{int(page) + 1}"
        title = name + (f" ({urdu})" if urdu and urdu.lower() != name.lower() else "")
        note_txt = "".join(f"\n  NOTE: {t}" for _, t in notes)
        RECORDS.append(dict(
            id=f"Sr. {no}", kind="food", no=no, name=title, cat=code, pages=pages, values=values, notes=notes,
            names=f"{name} {urdu} {ALIASES.get(no, '')}",
            embed=f"{name}, {urdu}, {ALIASES.get(no, '')}. {CATEGORIES[code]}. {sci}",
            text=f"[Sr. {no}] {title}, {sci or 'no scientific name'} | {CATEGORIES[code]} | p. {pages} | per 100 g: {nutrient_line(values)}{note_txt}"))

    CATEGORIES["T"] = "Traditional Dishes"
    for line in DISH_DATA.strip().splitlines():
        no, name, words, p1, p2, vals, ingr, method = line.split("|")
        values = dict(zip(DISH_KEYS, vals.split()))
        notes = []
        if num(values["calcium"]) <= 3:
            notes.append(("calcium", f"printed as {values['calcium']} mg, very low against the main table "
                                     "(for example chapati is 81 mg in Sr. 19); check before use"))
        if no == "14":
            notes.append(("fibre", "printed as 12.0 g, the same figure as fat and high for a semolina dish; check before use"))
        note_txt = "".join(f"\n  NOTE: {t}" for _, t in notes)
        RECORDS.append(dict(
            id=f"Dish {no}", kind="dish", no=int(no), name=name, cat="T", pages=f"{p1}, {p2}", values=values, notes=notes,
            names=f"{name} {words}", embed=f"{name}, {words}. Traditional dish recipe, ingredients, how to cook",
            text=f"[Dish {no}] {name} | Traditional dish | p. {p1} | per 100 g: {nutrient_line(values)}{note_txt}",
            recipe=f"\n  Ingredients (p. {p2}): {ingr}\n  Method: {method}"))

    CATEGORIES["W"] = "Weaning and Supplementary Food Mixes"
    for line in MIX_DATA.strip().splitlines():
        no, name, words, p1, vals, ingr, method = line.split("|")
        values = dict(zip(MIX_KEYS, vals.split()))
        RECORDS.append(dict(
            id=f"Mix {no}", kind="mix", no=int(no), name=name, cat="W", pages=p1, values=values, notes=[],
            names=f"{name} {words}", embed=f"{name}, {words}. Recipe for infants and children",
            text=f"[Mix {no}] {name} | p. {p1} | per 100 g: {nutrient_line(values)}",
            recipe=f"\n  Ingredients: {ingr}\n  Method: {method}"))

    for i, (title, page, words, content) in enumerate(TEXT_DATA, 1):
        RECORDS.append(dict(
            id=f"Text {i}", kind="text", no=i, name=title, cat="", pages=page, values={}, notes=[], names="",
            embed=f"{title}. {words}", text=f"[{title}, p. {page}]\n{content}"))


build_records()
BY_ID = {r["id"]: r for r in RECORDS}
RDA_ID = next(r["id"] for r in RECORDS if r["name"].startswith("Table 3"))


# ----------------------------------------------------------------------------
# 6. EMBEDDINGS + FAISS INDEX (created on every startup)
# ----------------------------------------------------------------------------
class NeuralEmbedder:
    """all-MiniLM-L6-v2 through ONNX Runtime. About 90 MB, no PyTorch."""
    label = EMBED_MODEL

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(EMBED_MODEL, cache_dir=CACHE_DIR, threads=1)

    def __call__(self, texts):
        return np.array(list(self.model.embed(texts, batch_size=8)), dtype="float32")


class HashEmbedder:
    """Offline backup (character n-grams). Used only if the model cannot be downloaded."""
    label = "offline character n-gram vectors (backup)"

    def __call__(self, texts):
        out = np.zeros((len(texts), 1024), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                w = f"<{w}>"
                for n in (3, 4, 5):
                    for j in range(max(1, len(w) - n + 1)):
                        out[i, zlib.crc32(w[j:j + n].encode()) % 1024] += 1
        return np.sqrt(out)


def build_index():
    start = time.time()
    texts = [r["embed"] for r in RECORDS]
    try:
        embedder = NeuralEmbedder()
        vectors = embedder(texts)
    except Exception as e:  # no internet, model host down, ...
        print(f"[startup] Embedding model unavailable ({type(e).__name__}: {e}). Using the offline backup.", flush=True)
        embedder = HashEmbedder()
        vectors = embedder(texts)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])   # cosine similarity
    index.add(vectors)
    print(f"[startup] {index.ntotal} records embedded with {embedder.label} in {time.time() - start:.1f}s", flush=True)
    return embedder, index


EMBEDDER, INDEX = build_index()


def vector_search(query, k=8):
    q = EMBEDDER([query])
    faiss.normalize_L2(q)
    scores, ids = INDEX.search(q, k)
    return [(RECORDS[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


# ----------------------------------------------------------------------------
# 7. FOOD NAME MATCHING (exact names, Urdu names, spelling mistakes)
# ----------------------------------------------------------------------------
STOP = set("a an the of in and or with for to per is are was what which how much many does do i me my you g gram grams kg "
           "food foods table value values content nutrition nutritional nutrient nutrients composition amount about from "
           "ka ki ke mein hai kya kitna kitni main fluid recipe recipes mix traditional dish dishes".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 4 and w.endswith("oes"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


NAMED = [r for r in RECORDS if r["names"]]
for _r in NAMED:
    _r["tokens"] = set(words(_r["names"]))
    _r["main"] = words(re.sub(r"\(.*?\)", "", _r["name"]))
    _r["alias1"] = (words(ALIASES.get(_r["no"], "")) if _r["kind"] == "food" else [])[:1]
VOCAB = sorted({t for r in NAMED for t in r["tokens"]})


def fix(word):
    """Map a misspelled word to the closest known food word."""
    if word in VOCAB or len(word) < 4:
        return word
    near = difflib.get_close_matches(word, VOCAB, n=1, cutoff=0.82)
    return near[0] if near else word


def find_food(term, k=3):
    """Best matching foods/dishes for a name. Returns [(record, score 0-1, share of words matched)]."""
    q = [fix(w) for w in words(term)]
    if not q:
        return []
    hits = []
    for r in NAMED:
        common = [w for w in q if w in r["tokens"]]
        if not common:
            continue
        share = len(common) / len(q)
        score = 1.5 * share
        main = r["main"]
        score += 0.35 * sum(w in q for w in main) / max(1, len(main))       # whole name covered
        score += 0.15 * (bool(main) and main[0] in q)                          # head word matches
        score += 0.10 * (r["alias1"] == q)                                     # everyday name, e.g. roti -> chapati
        score += 0.05 * (r["kind"] == "food")                                  # prefer the main table
        hits.append((r, round(score / 2.15, 3), share))
    hits.sort(key=lambda h: -h[1])
    return hits[:k]


# ----------------------------------------------------------------------------
# 8. PLANNER: question -> JSON plan
# ----------------------------------------------------------------------------
PLAN_PROMPT = """You plan lookups in a database: the Food Composition Table for Pakistan (2001), nutrients per 100 g.
Turn the user's latest question (any language, use the chat history for follow-ups) into ONE JSON object and output only the JSON:
{"query": "the question as a short standalone English search query",
 "foods": ["English names of every specific food or dish asked about, max 8"],
 "portions": [{"food": "boiled rice", "grams": 250}],
 "rankings": [{"nutrient": "iron", "order": "high", "category": "C", "limit": 10, "min": null, "max": null}]}
Rules:
- portions: only when the user gives a weight (convert kg, and ml of milk or juice at 1 g/ml). Otherwise [].
- rankings: only for highest/lowest/richest/list/average/above/below questions. Otherwise []. order is "high" or "low". limit up to 30.
- nutrient is one of: """ + ", ".join(NKEYS) + """
- category is null for all foods, or one of: """ + ", ".join(f"{k}={v}" for k, v in CATEGORIES.items()) + """
- For recipes, daily requirements, methods or other text questions, "query" is enough; add the dish to foods if there is one."""

NUTRIENT_WORDS = [
    ("vitamin_c", r"vit(amin)?\.?[ -]?c\b|ascorbic"), ("vitamin_a", r"vit(amin)?\.?[ -]?a\b|retinol"),
    ("beta_carotene", r"caroten"), ("thiamin", r"thiamin|\bb-?1\b"), ("riboflavin", r"riboflavin|\bb-?2\b"),
    ("niacin", r"niacin|\bb-?3\b"), ("cholesterol", r"cholesterol"), ("protein", r"protein"),
    ("carbohydrate", r"carb"), ("fibre", r"fib(re|er)"), ("energy", r"calori|energy|kcal"), ("moisture", r"moisture|water content"),
    ("calcium", r"calcium"), ("phosphorus", r"phosph"), ("iron", r"\biron\b"), ("zinc", r"\bzinc\b"),
    ("iodine", r"iodine"), ("fat", r"\bfats?\b|lipid"), ("ash", r"\bash\b"),
]
CATEGORY_WORDS = [
    ("A", r"cereal|grain"), ("B", r"legume|pulse|\bdaa?ls?\b|beans\b"), ("C", r"vegetable|sabz"), ("D", r"\broots?\b|tuber"),
    ("E", r"spice|condiment"), ("G", r"\bnuts?\b|dry fruit"), ("F", r"fruit"), ("H", r"dairy"), ("I", r"\bmeats?\b"),
    ("J", r"\bfish|seafood"), ("K", r"\beggs\b"), ("L", r"\boils?\b|fats and oils"), ("M", r"sweets|beverage|drinks"),
    ("T", r"\bdish|traditional"), ("W", r"weaning|supplementary"),
]
HIGH = r"\b(highest|higher|most|rich|richest|top|best|maximum|max|high|above|over|more than|at least|average|mean|list|rank|good source)\b"
LOW = r"\b(lowest|lower|least|minimum|min|low|below|under|less than|poorest)\b"


def rule_plan(question):
    """Keyword planner, used when Groq cannot be reached."""
    q = question.lower()
    portions = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(kg|grams?|gms?|g|ml)\b\s*(?:of\s+)?([a-z ()]+?)(?=\s*(?:,|\+|\band\b|\bwith\b|\bplus\b|\d|\?|\.|$))", q):
        portions.append({"food": m[3].strip(), "grams": float(m[1]) * (1000 if m[2] == "kg" else 1)})
    found = [k for k, rx in NUTRIENT_WORDS if re.search(rx, q)]
    rankings, low, high = [], re.search(LOW, q), re.search(HIGH, q)
    if found and (low or high) and not portions:
        cat = next((c for c, rx in CATEGORY_WORDS if re.search(rx, q)), None)
        top = re.search(r"\b(?:top|best|highest|lowest)\s+(\d+)", q)
        lim = re.search(r"(?:above|over|more than|at least|below|under|less than)\s+(\d+(?:\.\d+)?)", q)
        bound = float(lim[1]) if lim else None
        rankings = [{"nutrient": n, "order": "low" if low else "high", "category": cat, "limit": int(top[1]) if top else 10,
                     "min": bound if not low else None, "max": bound if low else None} for n in found[:2]]
    foods = []
    if not rankings:
        parts = re.split(r"\b(?:and|vs|versus|or|with|than|between|compare)\b|[,+?]", q)
        for p in parts:
            p = " ".join(w for w in re.findall(r"[a-z]+", p) if w not in STOP and not any(re.search(rx, w) for _, rx in NUTRIENT_WORDS))
            known = " ".join(w for w in words(p) if fix(w) in VOCAB)
            if known:
                foods.append(known)
    return {"query": question, "foods": foods[:8], "portions": portions[:10], "rankings": rankings}


def check_plan(raw, question):
    """Never trust model output: keep only well-formed fields."""
    plan = {"query": str(raw.get("query") or question)[:400], "foods": [], "portions": [], "rankings": []}
    as_list = lambda x: x if isinstance(x, list) else []
    plan["foods"] = [str(f)[:60] for f in as_list(raw.get("foods")) if f][:8]
    for p in as_list(raw.get("portions"))[:10]:
        try:
            grams = float(p["grams"])
            if 0 < grams <= 100000:
                plan["portions"].append({"food": str(p["food"])[:60], "grams": grams})
        except (KeyError, TypeError, ValueError):
            pass
    for r in as_list(raw.get("rankings"))[:3]:
        if not isinstance(r, dict) or r.get("nutrient") not in NKEYS:
            continue
        item = {"nutrient": r["nutrient"], "order": "low" if r.get("order") == "low" else "high",
                "category": r.get("category") if r.get("category") in list(CATEGORIES) else None, "limit": 10, "min": None, "max": None}
        for key in ("limit", "min", "max"):
            try:
                item[key] = float(r[key])
            except (KeyError, TypeError, ValueError):
                pass
        item["limit"] = int(min(30, max(1, item["limit"])))
        plan["rankings"].append(item)
    return plan


# ----------------------------------------------------------------------------
# 9. CALCULATIONS IN PYTHON (rankings, averages, portions)
# ----------------------------------------------------------------------------
def rank_foods(r):
    key, cat = r["nutrient"], r["category"]
    pool = [f for f in RECORDS if f["values"] and (f["cat"] == cat if cat else f["kind"] == "food")]
    rows = [(num(f["values"].get(key)), f) for f in pool]
    missing = sum(v is None for v, _ in rows)
    rows = [(v, f) for v, f in rows if v is not None]
    if not rows:
        return f"RANKING: {LABEL[key]} is not reported for this group."
    vals = [v for v, _ in rows]
    scope = CATEGORIES[cat] if cat else "all 198 foods in the main table"
    out = [f"RANKING computed from {scope}: {LABEL[key]} ({UNIT[key]} per 100 g), {'lowest' if r['order'] == 'low' else 'highest'} first",
           f"Group statistics over {len(vals)} foods with data ({missing} not reported): mean {np.mean(vals):.2f}, median {np.median(vals):.2f}, min {min(vals):g}, max {max(vals):g}"]
    if r["min"] is not None:
        rows = [x for x in rows if x[0] >= r["min"]]
    if r["max"] is not None:
        rows = [x for x in rows if x[0] <= r["max"]]
    if r["min"] is not None or r["max"] is not None:
        out.append(f"{len(rows)} foods meet the limit (min {r['min']}, max {r['max']})")
    rows.sort(key=lambda x: x[0], reverse=r["order"] == "high")
    if r["order"] == "low" and rows and rows[0][0] == 0:
        out.append(f"{sum(v == 0 for v, _ in rows)} foods tie at 0")
    for v, f in rows[:r["limit"]]:
        flag = "".join(f" (NOTE: {t})" for k, t in f["notes"] if k == key)
        out.append(f"- {f['name']} [{f['id']}]: {v:g}{flag}")
    return "\n".join(out)


def portion_total(portions):
    total, gaps, lines, used = {k: 0.0 for k in NKEYS}, {}, [], []
    for p in portions:
        hits = find_food(p["food"], 3)
        if not hits or hits[0][2] < 0.6:      # e.g. "sweet potato" must not be counted as potato
            near = ", ".join(f"{h[0]['name']} [{h[0]['id']}]" for h in hits) or "none"
            lines.append(f"- {p['food']}: NO ENTRY in the book, left out of the total (nearest names: {near})")
            continue
        rec = hits[0][0]
        used.append(rec)
        item = {}
        for k in NKEYS:
            v = num(rec["values"].get(k))
            if v is None:
                gaps.setdefault(k, []).append(rec["name"])
            else:
                item[k] = v * p["grams"] / 100
                total[k] += item[k]
        show = "; ".join(f"{LABEL[k]} {item[k]:.1f} {UNIT[k]}" for k in ("energy", "protein", "fat", "carbohydrate", "fibre", "calcium", "iron") if k in item)
        show += "".join(f" (NOTE on {rec['name']}: {t})" for k, t in rec["notes"] if k)
        other = ", ".join(f"{h['name']} [{h['id']}]" for h, _, _ in hits[1:])
        lines.append(f"- {p['grams']:g} g {rec['name']} [{rec['id']}] (user wrote '{p['food']}'; other possible entries: {other or 'none'}): {show}")
    if not used:
        return "\n".join(["PORTIONS"] + lines), used
    tot = "; ".join(f"{LABEL[k]} {total[k]:.2f} {UNIT[k]}" + (" (incomplete)" if k in gaps else "")
                    for k in NKEYS if k != "iodine" and len(gaps.get(k, [])) < len(used))
    return "\n".join(["PORTIONS computed from the per-100 g values"] + lines + [f"TOTAL: {tot}"]), used


# ----------------------------------------------------------------------------
# 10. RETRIEVAL: plan -> context for the LLM
# ----------------------------------------------------------------------------
RECIPE_RX = r"recipe|ingredient|prepar|cook|make|method|banane|tarika"
RDA_RX = r"\brda\b|daily|per day|requirement|allowance|recommended|pregnan|lactat|need\b|enough"


def retrieve(plan, question):
    blocks, used = [], []
    asked = f"{question} {plan['query']}".lower()
    want_recipe = bool(re.search(RECIPE_RX, asked))

    def add(rec):
        if rec["id"] not in {u["id"] for u in used}:
            used.append(rec)

    for r in plan["rankings"]:
        blocks.append(rank_foods(r))
    if plan["portions"]:
        block, recs = portion_total(plan["portions"])
        blocks.append(block)
        for rec in recs:
            add(rec)
    per_food = 4 if len(plan["foods"]) <= 1 else 2
    unknown_name = False
    for name in plan["foods"]:
        hits = find_food(name, per_food)
        if not hits or hits[0][2] < 1:
            unknown_name = True
            blocks.append(f"NAME CHECK: the book has no exact entry for '{name}'. Records below are only the nearest names.")
        for rec, score, _ in hits:
            if score >= hits[0][1] - 0.2:
                add(rec)
    if re.search(RDA_RX, asked):
        add(BY_ID[RDA_ID])
    semantic = vector_search(plan["query"], 8)
    specific = bool(plan["rankings"] or plan["foods"] or plan["portions"]) and not unknown_name
    room = 2 if specific else 6
    for rec, score in semantic:
        if specific and rec["kind"] != "text":   # the named foods are already there; do not add look-alikes
            continue
        if room and score > 0.3 and rec["id"] not in {u["id"] for u in used}:
            add(rec)
            room -= 1
    if not used and not blocks:
        for rec, _ in semantic[:3]:
            add(rec)

    size, kept = sum(len(b) for b in blocks), []
    for i, rec in enumerate(used):
        text = rec["text"] + (rec["recipe"] if rec.get("recipe") and (want_recipe or i < 1) else "")
        if size + len(text) > MAX_CONTEXT_CHARS:
            continue
        size += len(text)
        blocks.append(text)
        kept.append(rec)
    return "\n\n".join(blocks)[:MAX_CONTEXT_CHARS], kept


# ----------------------------------------------------------------------------
# 11. GROQ
# ----------------------------------------------------------------------------
ANSWER_PROMPT = """You answer questions about the Food Composition Table for Pakistan (Revised 2001).
Use ONLY the DATA block for every number and fact from the book.
- Values are per 100 g of edible portion. Always give units.
- Cite the source in brackets after each food, for example [Sr. 62], [Dish 13], [Mix 1], or the page for text, for example (p. iii).
- If several entries fit (raw and cooked, or cow and buffalo milk), give them or say which one you used.
- RANKING and PORTIONS blocks were calculated over the full table. Use their results as they are; do not recalculate or reorder them.
- When a line has a NOTE about a doubtful printed value and you use that value, tell the user. Never silently correct it.
- "Not reported" means no data. It does not mean zero.
- If the DATA does not contain the answer, say the book does not give it. Do not fill the gap from memory. You may add one short general explanation if it helps, marked "General knowledge, not from the book".
- For medical or infant feeding questions give the book's data and suggest a doctor or dietitian.
- Reply in the language and script of the user's question. Be direct and short. Use a markdown table to compare 3 or more items."""

_client = None


def groq_client():
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=GROQ_API_KEY, timeout=45, max_retries=0)
    return _client


def groq_chat(model, messages, max_tokens, stream=False):
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    return groq_client().chat.completions.create(
        model=model, messages=messages, temperature=0.1, max_completion_tokens=max_tokens, stream=stream, **extra)


def strip_think(text):
    """Some models put their reasoning in <think> tags; never show it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("<think>")[0].lstrip()


def make_plan(question, history):
    if GROQ_API_KEY:
        try:
            msgs = [{"role": "system", "content": PLAN_PROMPT}] + history[-4:] + [{"role": "user", "content": question}]
            reply = groq_chat(PLANNER_MODEL, msgs, 700).choices[0].message.content or ""
            return check_plan(json.loads(re.search(r"\{.*\}", strip_think(reply), re.S)[0]), question)
        except Exception as e:
            print(f"[planner] {type(e).__name__}: {str(e)[:200]}. Using keyword rules.", flush=True)
    return rule_plan(question)


def history_text(history):
    """Gradio history -> short plain messages for the model."""
    out = []
    for m in history or []:
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        c = re.split(r"\n+<details>", str(c))[0]
        if c.strip() and m.get("role") in ("user", "assistant"):
            out.append({"role": m["role"], "content": c.strip()[:700]})
    return out


def footer(context, used):
    names = ", ".join(f"{r['name']} [{r['id']}, p. {r['pages']}]" if r["kind"] != "text" else f"{r['name']} [p. {r['pages']}]" for r in used)
    data = context.replace("&", "&amp;").replace("<", "&lt;")
    return (f"\n\n<details><summary>Show the book data used for this answer</summary>\n\n"
            + (f"**Records:** {names}\n\n" if names else "") + f"<pre style='white-space:pre-wrap'>{data}</pre>\n\n</details>")


def answer(question, history=None):
    """Generator: yields the growing answer text."""
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        yield "Please type a question."
        return
    hist = history_text(history)
    context, used = retrieve(make_plan(question, hist), question)
    raw_data = f"<pre style='white-space:pre-wrap'>{context.replace('&', '&amp;').replace('<', '&lt;')}</pre>"
    if not GROQ_API_KEY:
        yield "**GROQ_API_KEY is not set**, so no written answer is possible. This is the matching data from the book:\n\n" + raw_data
        return
    messages = ([{"role": "system", "content": ANSWER_PROMPT}] + hist[-4:]
                + [{"role": "user", "content": f"DATA:\n{context}\n\nQUESTION: {question}"}])
    problem = ""
    for model in ANSWER_MODELS:
        text = ""
        try:
            for chunk in groq_chat(model, messages, 1800, stream=True):
                if chunk.choices and chunk.choices[0].delta.content:
                    text += chunk.choices[0].delta.content
                    shown = strip_think(text)
                    if shown:
                        yield shown
            if strip_think(text):
                yield strip_think(text) + footer(context, used)
                return
            problem = f"{model} returned an empty answer"
        except Exception as e:
            problem = f"{type(e).__name__}"
            print(f"[groq] {model}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            if type(e).__name__ == "AuthenticationError":
                yield "**Groq rejected the API key.** Check GROQ_API_KEY. This is the matching data from the book:\n\n" + raw_data
                return
    reason = "The free Groq limit is used up for now; try again in a minute (or tomorrow if the daily limit is reached)." \
        if "RateLimit" in problem else f"Groq could not answer ({problem})."
    yield f"**{reason}** This is the matching data from the book:\n\n{raw_data}"


# ----------------------------------------------------------------------------
# 12. USER INTERFACE
# ----------------------------------------------------------------------------
EXAMPLES = [
    "How much iron is in spinach (palak)?",
    "Which 10 foods are highest in protein?",
    "Compare chapati, naan and paratha",
    "Calories in 250 g boiled rice and 150 g cooked lentils",
    "Recipe and nutrition of biryani",
    "Daily iron requirement of pregnant women",
    "دودھ میں کیلشیم کتنا ہوتا ہے؟",
    "How was vitamin C measured?",
]


def browse(category, text):
    code = next((c for c, n in CATEGORIES.items() if n == category), None)
    wanted = words(text or "")
    rows = []
    for r in RECORDS:
        if not r["values"] or (code and r["cat"] != code):
            continue
        if wanted and not all(any(t.startswith(w) for t in r["tokens"]) for w in wanted):
            continue
        rows.append([r["id"], r["name"]] + [clean(r["values"].get(k) or "-") for k in NKEYS] + ["; ".join(t for _, t in r["notes"])])
    return rows


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Pakistan Food Composition Assistant") as demo:
        gr.Markdown("# Pakistan Food Composition Assistant\n"
                    "Answers from the *Food Composition Table for Pakistan (Revised 2001)*: 198 foods, 17 traditional dishes, "
                    "9 weaning and supplementary mixes. Values are per 100 g of edible portion. Ask in English, Urdu or Roman Urdu.")
        if not GROQ_API_KEY:
            gr.Markdown("**Setup needed:** set the `GROQ_API_KEY` environment variable and restart. Until then only raw data is shown.")
        with gr.Tab("Ask"):
            gr.ChatInterface(fn=answer, examples=EXAMPLES, cache_examples=False, concurrency_limit=2,
                             chatbot=gr.Chatbot(height=480, show_label=False),
                             textbox=gr.Textbox(placeholder="Ask about a food, nutrient, dish or recipe", max_length=MAX_QUESTION_CHARS,
                                                show_label=False, container=False, scale=7))
        with gr.Tab("Browse the table"):
            with gr.Row():
                cat = gr.Dropdown(["All"] + list(CATEGORIES.values()), value="All", label="Food group")
                txt = gr.Textbox(label="Search by name (English or Roman Urdu)")
            head = ["No.", "Name"] + [f"{l} ({u})" for _, l, u in NUTRIENTS] + ["Notes"]
            table = gr.Dataframe(value=browse("All", ""), headers=head, interactive=False)
            cat.change(browse, [cat, txt], table)
            txt.change(browse, [cat, txt], table)
        gr.Markdown("For information and research. Not medical advice. Doubtful printed values are flagged, not corrected.")
    return demo


if __name__ == "__main__":
    if "--warmup" in sys.argv:      # used in Render's build step: downloads the model once
        sys.exit(0)
    in_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    build_ui().queue(max_size=20).launch(
        server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")),
        share=in_colab, show_error=True, ssr_mode=False)
