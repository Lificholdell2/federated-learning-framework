import tensorflow as tf
from src.aggregation.fedavg import FedAvg
from src.client import Client

class Server:
    def __init__(self, model_architecture="cnn", num_clients=10):
        self.model = self._build_model(model_architecture)
        self.num_clients = num_clients
        self.aggregator = FedAvg()

    def _build_model(self, model_architecture):
        if model_architecture == "cnn":
            model = tf.keras.models.Sequential([
                tf.keras.layers.Conv2D(32, (3, 3), activation=\'relu\', input_shape=(32, 32, 3)),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), activation=\'relu\'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(64, activation=\'relu\'),
                tf.keras.layers.Dense(10, activation=\'softmax\')
            ])
            model.compile(optimizer=\'adam\', loss=\'sparse_categorical_crossentropy\', metrics=[\'accuracy\'])
            return model
        else:
            raise ValueError("Unsupported model architecture")

    def start_training(self, clients, num_rounds, epochs_per_round):
        for round_num in range(num_rounds):
            print(f"\nFederated Round {round_num + 1}/{num_rounds}")
            client_weights = []
            for client in clients:
                client.set_weights(self.model.get_weights())
                client_weights.append(client.train(epochs_per_round))
            
            global_weights = self.aggregator.aggregate(client_weights)
            self.model.set_weights(global_weights)

    def evaluate_global_model(self):
        # Simulate evaluation on a global test set
        (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        x_test = x_test.astype(\'float32\') / 255.0
        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        return accuracy
