#!/usr/bin/env python3
"""Minimal test to isolate the import issue"""

import asyncio
import websockets
import json
import sqlite3
from datetime import datetime, timedelta
from collections import deque, Counter
import statistics
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
warnings.filterwarnings('ignore')

class DigitLSTM(nn.Module):
    """Advanced LSTM network for sequence prediction"""
    def __init__(self, input_size=1, hidden_size=128, num_layers=3, num_classes=10, dropout=0.3):
        super(DigitLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])  # Take last time step
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

class DigitDataset(Dataset):
    """Dataset for digit sequences"""
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.LongTensor([self.labels[idx]])

class AdvancedMLTradingBot:
    def __init__(self, app_id, api_token, max_stake=10, initial_stake=1, daily_loss_limit=50):
        print("🤖 AdvancedMLTradingBot initialized")
        self.app_id = app_id
        self.api_token = api_token
        # Initialize basic attributes only
        self.models = {}
        self.scalers = {}
        print("✅ Basic initialization complete")

    async def initialize_ml_models(self):
        print("🧠 Initializing ML models...")
        # Initialize traditional ML models
        print("   Loading Random Forest...")
        self.models['random_forest'] = RandomForestClassifier(n_estimators=100, random_state=42)

        print("   Loading Gradient Boosting...")
        self.models['gradient_boost'] = GradientBoostingClassifier(n_estimators=100, random_state=42)

        print("   Loading MLP Neural Network...")
        self.models['neural_net'] = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)

        print("   Loading LSTM Neural Network...")
        self.models['lstm_net'] = DigitLSTM()
        self.lstm_optimizer = optim.Adam(self.models['lstm_net'].parameters(), lr=0.001)
        self.lstm_criterion = nn.CrossEntropyLoss()

        # Advanced Hugging Face DistilGPT-2 Model - Fast and effective for volatile markets
        print("   Loading Hugging Face DistilGPT-2...")
        self.models['hugging_face'] = AutoModelForCausalLM.from_pretrained('distilgpt2')
        self.tokenizers = {}
        self.tokenizers['hugging_face'] = AutoTokenizer.from_pretrained('distilgpt2')
        self.tokenizers['hugging_face'].pad_token = self.tokenizers['hugging_face'].eos_token

        print("✅ All models loaded successfully!")

    def predict_next_digit(self, features):
        """Make ensemble prediction"""
        predictions = {}

        # Random Forest
        if 'random_forest' in self.models:
            rf_pred = self.models['random_forest'].predict(features.reshape(1, -1))[0]
            predictions['random_forest'] = int(rf_pred)

        # Gradient Boosting
        if 'gradient_boost' in self.models:
            gb_pred = self.models['gradient_boost'].predict(features.reshape(1, -1))[0]
            predictions['gradient_boost'] = int(gb_pred)

        # Neural Network
        if 'neural_net' in self.models:
            nn_pred = self.models['neural_net'].predict(features.reshape(1, -1))[0]
            predictions['neural_net'] = int(nn_pred)

        # LSTM (placeholder)
        predictions['lstm'] = 5  # Default prediction

        # Hugging Face (placeholder)
        predictions['hugging_face'] = 5  # Default prediction

        # Ensemble voting
        pred_counts = Counter(predictions.values())
        final_prediction = pred_counts.most_common(1)[0][0]

        return final_prediction

# Test functions
async def test_models():
    """Test mode to load and validate models without connecting to Deriv"""
    print("🤖 Testing Advanced ML Trading Bot Models...")

    bot = AdvancedMLTradingBot(
        app_id=105084,
        api_token="test_token",
        max_stake=5,
        initial_stake=1,
        daily_loss_limit=50
    )

    try:
        # Initialize models only
        await bot.initialize_ml_models()
        print("✅ All models loaded successfully!")

        # Test prediction with sample data
        sample_data = np.array([[0.5, 0.3, 0.7, 0.2, 0.8]])
        prediction = bot.predict_next_digit(sample_data)
        print(f"🎯 Sample prediction: {prediction}")

        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Run in test mode
        try:
            result = asyncio.run(test_models())
            if result:
                print("\n🎉 Model test completed successfully!")
            else:
                print("\n💥 Model test failed!")
        except Exception as e:
            print(f"\n💥 Test error: {e}")
    else:
        print("Run with 'python minimal_test.py test' to test models")