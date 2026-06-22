<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,12,20&height=200&section=header&text=Sign%20Language%20Interpreter&fontSize=38&fontColor=fff&animation=twinkling&fontAlignY=35&desc=Real-Time%20Hand%20Gesture%20Recognition%20Powered%20by%20Deep%20Learning&descAlignY=58&descAlign=50" width="100%"/>

[![GitHub Stars](https://img.shields.io/github/stars/jeswinjones4004/sign-language-interpreter?style=for-the-badge&logo=github&color=f59e0b)](https://github.com/jeswinjones4004/sign-language-interpreter/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/jeswinjones4004/sign-language-interpreter?style=for-the-badge&logo=github&color=8b5cf6)](https://github.com/jeswinjones4004/sign-language-interpreter/network)
[![License](https://img.shields.io/github/license/jeswinjones4004/sign-language-interpreter?style=for-the-badge&color=22c55e)](LICENSE)
[![Issues](https://img.shields.io/github/issues/jeswinjones4004/sign-language-interpreter?style=for-the-badge&color=ef4444)](https://github.com/jeswinjones4004/sign-language-interpreter/issues)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

[🐛 Report Bug](https://github.com/jeswinjones4004/sign-language-interpreter/issues) · [✨ Request Feature](https://github.com/jeswinjones4004/sign-language-interpreter/issues) · [🌐 Website](https://www.impairment.com)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Supported Signs](#-supported-signs)
- [Tech Stack](#-tech-stack)
- [Database Schema](#-database-schema)
- [Getting Started](#-getting-started)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌟 Overview

> **A real-time sign language interpreter that uses computer vision and deep learning to recognize hand gestures — numbers, alphabets, and common words — directly from a webcam feed, logging every prediction to a PostgreSQL database.**

People with hearing or speech impairments rely on sign language, but most digital systems lack the ability to understand it in real time. This project bridges that communication gap by processing live webcam frames through three purpose-trained Keras/TensorFlow `.h5` models — one each for **numbers (1–9)**, **alphabets (A–Z)**, and **common words** — using `cvzone`'s hand tracking on top of OpenCV for hand isolation and normalization.

Every recognized gesture is stored with its label, accuracy score, date, and time in a PostgreSQL database, enabling usage analytics, session history, and accessibility auditing. The project is also linked to the domain [www.impairment.com](https://www.impairment.com), indicating a planned web-facing deployment.

### Why Sign Language Interpreter?

| Problem | Solution |
|---------|----------|
| No real-time digital translation of sign language | Live webcam feed processed at every frame via OpenCV + cvzone |
| Single model struggles with numbers, letters, and words | Three specialized Keras models, switchable with keyboard keys |
| Duplicate predictions flood the output | `last_label` deduplication — only new unique gestures are logged |
| No record of predictions for analysis | Every confident prediction auto-inserted into PostgreSQL with timestamp |
| Two-handed signs need special handling | Bounding box merge logic for up to 2 simultaneous hands |

---

## ✨ Features

<div align="center">

| Feature | Description |
|---------|-------------|
| 🖐️ **Multi-Hand Detection** | Detects and tracks up to 2 hands simultaneously; merges bounding boxes for two-handed signs |
| 🧠 **3 Specialized AI Models** | Separate Keras `.h5` models for Numbers (1–9), Alphabets (A–Z), and Words (16 gestures) |
| ⌨️ **Live Model Switching** | Press `1`, `2`, or `3` on the keyboard to switch between Number, Alphabet, and Word models in real time |
| 🎯 **Confidence Thresholding** | Predictions only accepted above 85% confidence — filters out ambiguous gestures |
| 🔁 **Deduplication Logic** | Tracks `last_label` to avoid logging the same sign repeatedly while held |
| 🗄️ **PostgreSQL Logging** | Each accepted prediction auto-saved with label, accuracy, date, and time via `psycopg2` |
| 📐 **Aspect-Ratio Normalization** | Hand crop resized to a 300×300 white canvas preserving aspect ratio before model inference |
| 🖼️ **Live Preview Windows** | Separate OpenCV windows show raw crop and normalized white canvas alongside the main feed |
| 🌐 **Web Deployment Ready** | CNAME configured for [www.impairment.com](https://www.impairment.com) |

</div>

---

## 🏗️ Architecture

```mermaid
graph TD
    CAM[🎥 Webcam\ncv2.VideoCapture] --> OCV[OpenCV Frame Capture]
    OCV --> HD[cvzone HandDetector\nmaxHands=2]

    HD -->|No hands| DISP[Display Frame]
    HD -->|1 or 2 hands| BB[Bounding Box Extraction\n+ Offset Padding]

    BB --> CROP[Image Crop\nfrom frame]
    CROP --> NORM[Aspect-Ratio Normalization\n300x300 White Canvas]

    KEY[⌨️ Keyboard Input\n1 / 2 / 3] --> SEL{Model Selector\ncurrent_model}

    SEL -->|1| M1[Numbers Model\nnumbers_model.h5]
    SEL -->|2| M2[Alphabet Model\nalphabet_model.h5]
    SEL -->|3| M3[Words Model\nwords_model.h5]

    NORM --> M1
    NORM --> M2
    NORM --> M3

    M1 -->|confidence > 85%| PRED[Prediction + Label]
    M2 -->|confidence > 85%| PRED
    M3 -->|confidence > 85%| PRED

    PRED -->|label != last_label| DB[(PostgreSQL\nsign_language_db)]
    PRED --> OVL[Overlay Text on Frame\ncv2.putText]
    OVL --> DISP
```

The system captures frames from the webcam via OpenCV, passes them through `cvzone`'s `HandDetector` to locate hand regions, crops and normalizes the hand image onto a 300×300 white canvas (preserving aspect ratio), then feeds it to whichever of the three Keras classifiers is currently active. If the top prediction exceeds 85% confidence and differs from the previous label, it gets displayed on screen and written to the PostgreSQL database.

---

## 🤟 Supported Signs

### Numbers Model — `numbers_model.h5`
| Sign | Label |
|------|-------|
| ✌️ | 1, 2, 3, 4, 5, 6, 7, 8, 9 |

### Alphabet Model — `alphabet_model.h5`
Recognizes all **26 letters** of the ASL alphabet:

`A B C D E F G H I J K L M N O P Q R S T U V W X Y Z`

### Words Model — `words_model.h5`
Recognizes **16 common sign language words**:

| | | | |
|--|--|--|--|
| Afraid | Agree | Bad | Become |
| Doctor | Pain | Pray | Stand |
| Small | Skin | Specific | Secondary |
| Warn | Work | You | Today |

---

## 🛠️ Tech Stack

| Technology | Purpose | Details |
|------------|---------|---------|
| Python | Core language | v3.8+ |
| OpenCV (`cv2`) | Webcam capture & frame display | Real-time video processing |
| cvzone `HandTrackingModule` | Hand landmark detection | Built on MediaPipe |
| cvzone `ClassificationModule` | Keras model inference wrapper | Loads `.h5` + labels |
| TensorFlow / Keras | Deep learning models | `.h5` format (Numbers, Alphabets, Words) |
| NumPy | Image array manipulation | Canvas creation & resizing |
| psycopg2 | PostgreSQL adapter | Prediction logging |
| PostgreSQL | Prediction database | Local instance on port 5432 |

---

## 🗄️ Database Schema

Database: `sign_language_db`  
Table: `public.sign_language_predictions`

```sql
CREATE TABLE public.sign_language_predictions (
    id               SERIAL PRIMARY KEY,
    prediction_date  DATE        NOT NULL DEFAULT CURRENT_DATE,
    prediction_time  TIME        NOT NULL DEFAULT CURRENT_TIME,
    label            VARCHAR(50) NOT NULL,
    accuracy         FLOAT       NOT NULL
);
```

Every time a new sign is confidently recognized (above 85% confidence and different from the previous label), a row is inserted automatically:

```
id | prediction_date | prediction_time | label   | accuracy
---+-----------------+-----------------+---------+---------
 1 | 2025-06-19      | 14:23:01.421    | A       | 0.9712
 2 | 2025-06-19      | 14:23:05.118    | Doctor  | 0.9341
```

---

## 🚀 Getting Started

### Prerequisites

- **Python** >= 3.8
- **PostgreSQL** running locally on port `5432`
- A working **webcam**
- Required Python packages (install via pip)

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/jeswinjones4004/sign-language-interpreter.git
cd sign-language-interpreter
git checkout mvp
```

**2. Install dependencies**
```bash
pip install opencv-python cvzone tensorflow numpy psycopg2-binary
```

**3. Set up the PostgreSQL database**
```sql
-- Connect to PostgreSQL and run:
CREATE DATABASE sign_language_db;

\c sign_language_db

CREATE TABLE public.sign_language_predictions (
    id               SERIAL PRIMARY KEY,
    prediction_date  DATE        NOT NULL DEFAULT CURRENT_DATE,
    prediction_time  TIME        NOT NULL DEFAULT CURRENT_TIME,
    label            VARCHAR(50) NOT NULL,
    accuracy         FLOAT       NOT NULL
);
```

**4. Configure database credentials**

Open `sign_language_db.py` and update your PostgreSQL credentials:
```python
conn = psycopg2.connect(
    host="localhost",
    dbname="sign_language_db",
    user="postgres",       # your PostgreSQL username
    password="your_pass",  # your PostgreSQL password
    port="5432"
)
```

**5. Verify database connection**
```bash
python db_test.py
# Expected output: Connected to database ✅ | Saved: TEST_LABEL (99.0%)
```

**6. Run the interpreter**
```bash
python Test.py
```

---

## 🔍 How It Works

```mermaid
sequenceDiagram
    participant User
    participant Webcam
    participant HandDetector
    participant Model
    participant PostgreSQL

    User->>Webcam: Show hand gesture
    Webcam->>HandDetector: Raw frame
    HandDetector->>HandDetector: Detect hand bounding box(es)
    HandDetector->>Model: 300x300 normalized hand image
    Model->>Model: Run inference (confidence > 85%?)
    alt New unique label
        Model->>PostgreSQL: INSERT label, accuracy, date, time
        Model->>Webcam: Overlay label text on frame
    else Same as last_label or low confidence
        Model->>Webcam: No overlay / no DB insert
    end
    User->>Webcam: Press 1/2/3 to switch model
```

**Keyboard Controls during runtime:**

| Key | Action |
|-----|--------|
| `1` | Switch to **Numbers** model (1–9) |
| `2` | Switch to **Alphabets** model (A–Z) |
| `3` | Switch to **Words** model (16 signs) |
| `q` / `Esc` | Quit the application |

---

## 📁 Project Structure

```
sign-language-interpreter/  (branch: mvp)
├── Models/
│   ├── numbers_model.h5        # Keras model — digits 1–9
│   ├── numbers_labels.txt      # Label map for numbers model
│   ├── alphabet_model.h5       # Keras model — A–Z
│   ├── alphabet_labels.txt     # Label map for alphabet model
│   ├── words_model.h5          # Keras model — 16 common words
│   └── words_labels.txt        # Label map for words model
├── Data/
│   ├── 1/ … 9/                 # Training image data — numbers
│   ├── A/ … Z/                 # Training image data — alphabets
│   └── (word folders)          # Training image data — words
├── Test.py                     # Main application entry point
├── sign_language_db.py         # PostgreSQL connection & insert logic
├── db_test.py                  # DB connection test script
├── CNAME                       # GitHub Pages domain → www.impairment.com
├── .gitignore
└── README.md
```

---

## 🤝 Contributing

Contributions are welcome! Ideas for enhancement:
- Add a Flask/FastAPI web interface to stream results to a browser
- Expand the Words model with more medical/everyday vocabulary
- Add text-to-speech output for recognized signs
- Build a sentence builder that concatenates recognized words

Steps to contribute:

1. Fork the repository
2. Create your feature branch
   ```bash
   git checkout -b feature/your-feature
   ```
3. Commit your changes
   ```bash
   git commit -m "feat: describe your change"
   ```
4. Push and open a Pull Request against the `mvp` branch

---

## 📄 License

Distributed under the ISC License. See [`LICENSE`](LICENSE) for details.

---

<div align="center">

Built with ❤️ by [Jeswin Jones](https://github.com/jeswinjones4004)

🌐 Deployed at [www.impairment.com](https://www.impairment.com)

⭐ Star this repo if it helped you!

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,12,20&height=120&section=footer" width="100%"/>

</div>
