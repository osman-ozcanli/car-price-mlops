---
title: Car Price Predictor
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.32.0"
app_file: app.py
pinned: false
license: mit
---

# 🚗 Car Price Predictor

Estimate the price of a US used vehicle from a few attributes. The estimate
comes from a LightGBM model trained on 552,941 auction records from 2015 and is
raised by 38% for general inflation.

This Space is the user-facing front-end of a full MLOps loop — the source
code, agents, retraining pipeline, and CI live at
**[Osman-Ozcanli/car-price-mlops](https://github.com/Osman-Ozcanli/car-price-mlops)**.

## How it works

1. Pick make, model and trim, then enter age, mileage and condition (1 to 5).
   State, colors and transmission are optional under **More details**.
2. Click **Estimate price** to get an estimate and a price range.
3. If you know the **actual** sale price, you can submit it.
   Three deterministic validation layers check the submission before it
   enters the feedback dataset.
4. A person approves feedback before it can be used. GitHub Actions trains a new
   model every week and publishes it only if it beats the current one.

## What this Space is not

- Not a valuation tool. We move 2015 prices to today with general inflation
  (×1.38). Used-car prices rose less than that, so estimates may run roughly 10%
  high.
- Not equally good everywhere. 18 of the 51 states (including DC) have no sales in
  the data. The app marks them and uses the national average.

All assumptions, open problems and past mistakes are listed in the
[project README](https://github.com/Osman-Ozcanli/car-price-mlops#known-limitations).

## Reading the result

- **The price** is the model's single best estimate.
- **The range** is measured, not guessed: it held the real price for about 8 in 10
  cars the model had never seen. It does not include the uncertainty of the
  inflation adjustment.

## Privacy

Feedback you submit is stored in a private HF dataset and used to retrain the
model. It holds the vehicle attributes you entered (including the state), the sale
price, a UTC timestamp, which model version answered, an automatic unusual-price
flag, and a random ID for the browser session, so that many submissions from one
visit can be reviewed together. No name, account or address is stored.

## Links

- 📦 Model: [`Osman-Ozcanli/car_price_prediction`](https://huggingface.co/Osman-Ozcanli/car_price_prediction)
- 🔧 Source code: [github.com/Osman-Ozcanli/car-price-mlops](https://github.com/Osman-Ozcanli/car-price-mlops)
