"""Tüm deneyleri çalıştırır: python main.py"""
from src.experiments import run_all

if __name__ == "__main__":  # Windows'ta paralel işlemler (n_jobs=-1) için gerekli
    run_all()
