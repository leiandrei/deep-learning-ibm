import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from keras.layers import Embedding
from keras.models import Model

class RecommenderNet(Model):

    def __init__(self, num_users, num_items, emb_size=16, **kwargs) -> None:
        super(RecommenderNet, self).__init__(**kwargs)
        self.num_users = num_users
        self.num_items = num_items
        self.emb_size = emb_size

        # user emb layer
        self.user_embedding_layer = Embedding(
            input_dim=num_users, output_dim=emb_size,
            name='User_Embedding_Layer',
            embeddings_initializer='he_normal',
            embeddings_regularizer=keras.regularizers.l2(1e-6)
        )

        # user bias layer
        self.user_bias = Embedding(
            input_dim=num_users,
            output_dim=1,
            name='User_Bias'
        )

        # item emb layer
        self.item_embedding_layer = Embedding(
            input_dim=num_items, output_dim=emb_size,
            name='Item_Embedding_Layer', embeddings_initializer='he_normal',
        )

        # item bias layer
        self.item_bias = Embedding(
            input_dim=num_items,
            output_dim=1,
            name='Item_Bias'
        )

    def call(self, inputs):

        user_vec = self.user_embedding_layer(inputs[:, 0])
        user_b = self.user_bias(inputs[:, 0])

        item_vec = self.item_embedding_layer(inputs[:, 1])
        item_b = self.item_bias(inputs[:, 1])

        dot_user_items = tf.reduce_sum(user_vec * item_vec, axis=1, keepdims=True)
        x = dot_user_items + user_b + item_b 

        return tf.nn.relu(x)


def load_data(url: str) -> pd.DataFrame:
    data = pd.read_csv(url)
    return data

def process_dataset(raw_data: pd.DataFrame):

    encoded_data = raw_data.copy()

    # mapping user ids to indices
    user_list = encoded_data['user'].unique().tolist()
    user_id2idx_dict = {x: i for i, x in enumerate(user_list)}
    user_idx2id_dict = {i: x for i, x in enumerate(user_list)}

    # mapping course ids to indices
    course_list = encoded_data['item'].unique().tolist()
    course_id2idx_dict = {x: i for i, x in enumerate(course_list)}
    course_idx2id_dict = {i: x for i, x in enumerate(course_list)}

    encoded_data['user'] = encoded_data['user'].map(user_id2idx_dict)
    encoded_data['item'] = encoded_data['item'].map(course_id2idx_dict)
    encoded_data['rating'] = encoded_data['rating'].values.astype('float32')

    return encoded_data, user_idx2id_dict, course_idx2id_dict

def generate_split_datasets(dataset, scale=True):

    min_rating = min(dataset['rating'])
    max_rating = max(dataset['rating'])

    dataset = dataset.sample(frac=1, random_state=42)
    x = dataset[['user', 'item']].values

    if scale:
        denom = (max_rating - min_rating) if max_rating != min_rating else 1.0
        y = dataset['rating'].apply(lambda r: (r - min_rating) / denom).values
    else:
        y = dataset['rating'].values

    train_idx = int(.8 * dataset.shape[0])
    test_idx = int(.9 * dataset.shape[0])

    xtrain, xval, xtest = x[:train_idx], x[train_idx:test_idx], x[test_idx:]
    ytrain, yval, ytest = y[:train_idx], y[train_idx:test_idx], y[test_idx:]

    return xtrain, xval, xtest, ytrain, yval, ytest

def main() -> None:
    
    url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/ratings.csv"

    ratings = load_data(url)
    num_users = len(ratings['user'].unique())
    num_items = len(ratings['item'].unique())

    encoded_data, useridx2id_dict, course_idx2id_dict = process_dataset(ratings)
    xtrain, xval, xtest, ytrain, yval, ytest = generate_split_datasets(encoded_data)

    embedding_n = 16
    model = RecommenderNet(num_users, num_items, embedding_n)
    model.compile(optimizer=tf.keras.optimizers.Adam(),
                  loss=tf.losses.MeanSquaredError(),
                  metrics=[tf.keras.metrics.RootMeanSquaredError()])

    model.fit(xtrain, ytrain, batch_size=64, epochs=10,
              verbose=1, validation_data=(xval, yval))

    model.evaluate(xtest, ytest)
    model.summary()

    user_latent_features = model.get_layer('User_Embedding_Layer').get_weights()[0]
    print(f"User features shape: {user_latent_features.shape}")

    print(user_latent_features[0])

    item_latent_features = model.get_layer('Item_Embedding_Layer').get_weights()[0]
    print(f"Item features shape: {item_latent_features.shape}")

    print(item_latent_features[0])

    test_loss, test_rmse = model.evaluate(xtest, ytest, verbose=0)
    print(f"Test Loss (MSE): {test_loss:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")

if __name__ == "__main__":
    main()

