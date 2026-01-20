## 📁 Project Structure
``` bash
miniproject1
├── inference.sh
├── models
│   ├── model.pkl
│   └── vectorizer.pkl
├── predictions.csv
├── README.md
└── src
    ├── inference.py
    ├── train.py
    └── utils.py
```

## 🧰 Environment Setup

Make sure there's Python ≥ 3.8 installed. Then install the packages needed.<br>
Run

```bash
pip install pandas numpy scikit-learn joblib jieba
```
or
```bash
pip3 install pandas numpy scikit-learn joblib jieba
```

The first one (```pip```) works for me. 

## 🚀 Training

Run the following commands:
``` bash
cd miniproject1
python3 src/train.py
```

This will train the model and save the best-performing model and vectorizer to:
``` bash
miniproject1/models/model.pkl
miniproject1/models/vectorizer.pkl
```

## 🔮 Prediction
To obtain the predictions **locally**, run:
```bash
cd miniproject1
python3 src/inference.py --test_path <path/to/test.csv> --output_path predictions.csv
```
This will store predictions.csv to:
```bash
miniproject1/predictions.csv
```

To run predictions **on server**, run:
```bash
cd miniproject1
./inference.sh --test_path <path/to/test.csv/on/server>
```
Likewise, this will store predictions.csv to: 
```bash
miniproject1/predictions.csv
```
