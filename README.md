# Federated Learning Framework

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/Lificholdell2/federated-learning-framework?style=social)](https://github.com/Lificholdell2/federated-learning-framework/stargazers)

## Overview

This repository provides a **Federated Learning Framework** designed for collaborative machine learning without centralizing data. It enables multiple participants to jointly train a shared global model while keeping their individual data localized and private. This framework is ideal for applications requiring privacy-preserving machine learning, such as healthcare, finance, and mobile computing.

## Features

-   **Privacy-Preserving:** Data remains on local devices, enhancing privacy and security.
-   **Scalable Architecture:** Supports a large number of participants and distributed training.
-   **Flexible Aggregation Strategies:** Implements various model aggregation algorithms (e.g., FedAvg, FedProx).
-   **Secure Communication:** Encrypted communication channels for model updates.

## Installation

To get started with the Federated Learning Framework, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Lificholdell2/federated-learning-framework.git
    cd federated-learning-framework
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Example usage of the framework:

```python
import fed_learn as fl

# Initialize server and clients
server = fl.Server(model_architecture="cnn", num_clients=10)
clients = [fl.Client(client_id=i, data_path=f"data/client_{i}") for i in range(10)]

# Start federated training
server.start_training(clients, num_rounds=50, epochs_per_round=5)

# Evaluate the global model
accuracy = server.evaluate_global_model()
print(f"Global model accuracy: {accuracy}")
```

## Project Structure

```
. 
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── client.py
│   ├── server.py
│   └── aggregation/
│       └── fedavg.py
└── examples/
    └── cifar10_federated.py
```

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for details on how to get involved.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
