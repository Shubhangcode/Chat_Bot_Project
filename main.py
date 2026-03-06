import json
import random
import nltk
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class ChatbotModule(nn.Module):

    def __init__(self, input_size, output_size):
        super(ChatbotModule, self).__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):

        x = self.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.relu(self.fc2(x))
        x = self.dropout(x)

        x = self.fc3(x)

        return x


class ChatbotAssistant:

    def __init__(self, intents_path, function_mappings=None):

        self.model = None
        self.intents_path = intents_path

        self.document = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        self.function_mappings = function_mappings

        self.x = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):

        lemmatizer = nltk.WordNetLemmatizer()

        words = nltk.word_tokenize(text)

        words = [lemmatizer.lemmatize(word.lower()) for word in words]

        return words

    def bags_of_words(self, words):

        bag = [0] * len(self.vocabulary)

        for i, word in enumerate(self.vocabulary):
            if word in words:
                bag[i] = 1

        return bag

    def parse_intents(self):

        with open(self.intents_path, "r") as f:
            intent_data = json.load(f)

        self.intents = []
        self.intents_responses = {}
        self.vocabulary = []
        self.document = []

        for intent in intent_data["intents"]:

            tag = intent["tag"]

            if tag not in self.intents:
                self.intents.append(tag)
                self.intents_responses[tag] = intent["responses"]

            for pattern in intent["patterns"]:

                words = self.tokenize_and_lemmatize(pattern)

                self.vocabulary.extend(words)

                self.document.append((words, tag))

        self.vocabulary = sorted(set(self.vocabulary))

    def prepare_data(self):

        bags = []
        indices = []

        for doc in self.document:

            words = doc[0]

            bag = self.bags_of_words(words)

            intent_index = self.intents.index(doc[1])

            bags.append(bag)

            indices.append(intent_index)

        self.x = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size=8, lr=0.001, epochs=300):

        if self.x is None or self.y is None:
            print("Training data not prepared.")
            return

        x_tensor = torch.tensor(self.x, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(x_tensor, y_tensor)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModule(self.x.shape[1], len(self.intents))

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):

            running_loss = 0

            for batch_x, batch_y in loader:

                optimizer.zero_grad()

                outputs = self.model(batch_x)

                loss = criterion(outputs, batch_y)

                loss.backward()

                optimizer.step()

                running_loss += loss.item()

            print(f"Epoch {epoch+1}/{epochs} Loss: {running_loss/len(loader):.4f}")

    def save_model(self, model_path, dimensions_path):

        torch.save(self.model.state_dict(), model_path)

        with open(dimensions_path, "w") as f:

            json.dump(
                {
                    "input_size": self.x.shape[1],
                    "output_size": len(self.intents)
                },
                f
            )

    def load_model(self, model_path, dimension_path):

        with open(dimension_path, "r") as f:
            dimensions = json.load(f)

        self.model = ChatbotModule(
            dimensions["input_size"],
            dimensions["output_size"]
        )

        self.model.load_state_dict(torch.load(model_path))

    def process_message(self, input_message):

        words = self.tokenize_and_lemmatize(input_message)

        bag = self.bags_of_words(words)

        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():

            outputs = self.model(bag_tensor)

            probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(probabilities, dim=1)

        confidence = confidence.item()
        predicted_class = predicted_class.item()

        if confidence < 0.7:
            return "I am not trained to answer that yet."

        predicted_intent = self.intents[predicted_class]

        if self.function_mappings:
            if predicted_intent in self.function_mappings:
                return self.function_mappings[predicted_intent]()

        if self.intents_responses[predicted_intent]:
            return random.choice(self.intents_responses[predicted_intent])

        return "I don't know how to answer that."


def get_stocks():

    stocks = ["APPLE", "META", "NVDA", "GS", "MSFT"]

    return random.sample(stocks, 3)


if __name__ == "__main__":

    assistant = ChatbotAssistant(
        "intent.json",
        function_mappings={"stocks": get_stocks}
    )

    assistant.parse_intents()

    assistant.prepare_data()

    assistant.train_model(batch_size=8, lr=0.001, epochs=300)

    assistant.save_model("chatbot_model.pth", "dimension.json")

    while True:

        message = input("Enter your message: ")

        if message == "/quit":
            break

        response = assistant.process_message(message)

        print(response)