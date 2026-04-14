import tensorflow as tf

class Client:
    def __init__(self, client_id, data_path, model_architecture="cnn"):
        self.client_id = client_id
        self.data_path = data_path
        self.model = self._build_model(model_architecture)
        self.dataset = self._load_data(data_path)

    def _build_model(self, model_architecture):
        # Simple CNN for demonstration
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

    def _load_data(self, data_path):
        # Simulate loading data for each client
        # In a real scenario, this would load actual client-specific data
        (x_train, y_train), _ = tf.keras.datasets.cifar10.load_data()
        # Distribute data among clients (simplified for example)
        shard_size = len(x_train) // 10 # Assuming 10 clients
        start_idx = self.client_id * shard_size
        end_idx = (self.client_id + 1) * shard_size
        x_train_client = x_train[start_idx:end_idx]
        y_train_client = y_train[start_idx:end_idx]

        x_train_client = x_train_client.astype(\'float32\') / 255.0
        return tf.data.Dataset.from_tensor_slices((x_train_client, y_train_client)).batch(32)

    def train(self, epochs):
        self.model.fit(self.dataset, epochs=epochs, verbose=0)
        return self.model.get_weights()

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, weights):
        self.model.set_weights(weights)
