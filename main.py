"""Tüm deneyleri çalıştırır: python main.py"""
from src.experiments import SVMExperiment

if __name__ == "__main__":  # Windows'ta paralel işlemler (n_jobs=-1) için gerekli
    SVMExperiment().run()
