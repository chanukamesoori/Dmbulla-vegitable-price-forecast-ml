"""Build presentation figures and a five-minute PDF from evaluated results."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from .data import ROOT

REPORTS = ROOT / "reports"
GREEN, DARK, GOLD = "#28724a", "#153d2b", "#d6a24f"


def charts(report):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    val = report["validation"]
    names = ["Persistence", "Linear", "Ridge", "Random forest", "Gradient boost", "CatBoost d5", "CatBoost d4", "CatBoost d6", "Weather oracle"]
    keys = ["persistence", "linear", "ridge", "random_forest", "gradient_boosting", "catboost", "catboost_d4", "catboost_d6", "weather_catboost"]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [GOLD if k == "weather_catboost" else GREEN if k == report["selected_operational"] else "#a9beb0" for k in keys]
    ax.barh(names[::-1], [val[k]["mae"] for k in keys][::-1], color=colors[::-1])
    ax.set(xlabel="Validation MAE (LKR/kg)", title="2024 validation: model selection")
    ax.set_xlim(0, 55)
    fig.tight_layout(); fig.savefig(REPORTS / "model_comparison.png", dpi=170); plt.close(fig)
    groups = report["groups"][report["selected_operational"]]
    for field, filename, xlabel in [("horizon", "test_mae_by_horizon.png", "Forecast day"),
                                    ("vegetable", "test_mae_by_vegetable.png", "Vegetable")]:
        items = groups[field]
        names = list(items)
        values = [items[k]["mae"] for k in names]
        fig, ax = plt.subplots(figsize=(9, 4.4))
        ax.bar(names, values, color=GREEN)
        ax.set(ylabel="Test MAE (LKR/kg)", xlabel=xlabel, title=f"Price-only test MAE by {field}")
        ax.tick_params(axis="x", rotation=30 if field == "vegetable" else 0)
        fig.tight_layout(); fig.savefig(REPORTS / filename, dpi=170); plt.close(fig)


def presentation(report):
    out = REPORTS / "PRESENTATION_5_MIN.pdf"
    c = canvas.Canvas(str(out), pagesize=(960, 540))
    selected = report["selected_operational"]
    def page(kicker, title, lines, image=None):
        c.setFillColor(HexColor("#f5f8f2")); c.rect(0, 0, 960, 540, fill=1, stroke=0)
        c.setFillColor(HexColor(DARK)); c.rect(0, 500, 960, 40, fill=1, stroke=0)
        c.setFillColor(HexColor("#cbe3cf")); c.setFont("Helvetica-Bold", 12); c.drawString(42, 514, kicker.upper())
        c.setFillColor(HexColor(DARK)); c.setFont("Helvetica-Bold", 30); c.drawString(42, 450, title)
        c.setFont("Helvetica", 17)
        y = 390
        for line in lines:
            c.setFillColor(HexColor(DARK)); c.drawString(48, y, line); y -= 42
        if image: c.drawImage(str(REPORTS / image), 435, 70, width=480, height=295, preserveAspectRatio=True, anchor='c')
        c.setStrokeColor(HexColor("#bdd2c2")); c.line(42, 42, 918, 42)
        c.setFont("Helvetica", 10); c.setFillColor(HexColor("#617568"))
        c.drawString(42, 24, "Dambulla Vegetable Price Intelligence | Historical research prototype")
        c.showPage()
    page("1 / 5  -  35 seconds", "The question", [
        "Can one observed price support a useful", "seven-day wholesale outlook for Dambulla?",
        "Seven vegetables, one current price,", "one date, and a forecast weather CSV."])
    page("2 / 5  -  45 seconds", "Data and honest targets", [
        "15,177 observed price records, 2016-2026.", "9 districts of historical daily weather.",
        "67,308 exact-date horizon targets.", "Missing market dates were never invented."])
    page("3 / 5  -  55 seconds", "How the model was chosen", [
        "Chronological train / validation / test.", "Persistence, linear, ridge, forests, boosting.",
        "CatBoost depths 4, 5 and 6 tuned on 2024.", "Selected: price-only CatBoost depth 4."], "model_comparison.png")
    page("4 / 5  -  45 seconds", "What the test shows", [
        f"Price-only MAE: {report['test'][selected]['mae']:.2f} LKR/kg.",
        f"Persistence MAE: {report['test']['persistence']['mae']:.2f} LKR/kg.",
        "Improvement is small; performance varies by crop.", "No calibrated uncertainty interval."], "test_mae_by_vegetable.png")
    page("5 / 5  -  120 seconds including demonstration", "Demonstrate the seven-day outlook", [
        "Realized future weather is not an issued forecast.",
        f"Oracle-weather test MAE: {report['test']['weather_catboost']['mae']:.2f} LKR/kg.",
        "Select Carrot, enter the observed price and date, then upload the seven-day CSV.",
        "Show the price-only chart, experimental scenario and downloadable table."])
    c.save()
    return out


def main():
    report = json.loads((REPORTS / "evaluation.json").read_text())
    charts(report)
    print(presentation(report))


if __name__ == "__main__": main()
