from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Dropout


def build_baseline_rf(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
        class_weight='balanced',
    )


def build_tuned_rf(random_state: int, **kwargs) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=random_state, n_jobs=-1, **kwargs)


class MultiViewVAE(Model):
    def __init__(self, input_dim_t1: int, input_dim_flair: int, latent_dim: int = 6, beta: float = 0.3, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.beta = beta
        reg = tf.keras.regularizers.l2(1e-4)

        self.enc_t1_dense1 = Dense(128, activation='relu', kernel_regularizer=reg, name='t1_enc_dense1')
        self.enc_t1_dropout = Dropout(dropout_rate, name='t1_enc_dropout')
        self.enc_t1_dense2 = Dense(64, activation='relu', kernel_regularizer=reg, name='t1_enc_dense2')
        self.enc_t1_out = Dense(2 * latent_dim, name='t1_enc_out')

        self.enc_flair_dense1 = Dense(128, activation='relu', kernel_regularizer=reg, name='flair_enc_dense1')
        self.enc_flair_dropout = Dropout(dropout_rate, name='flair_enc_dropout')
        self.enc_flair_dense2 = Dense(64, activation='relu', kernel_regularizer=reg, name='flair_enc_dense2')
        self.enc_flair_out = Dense(2 * latent_dim, name='flair_enc_out')

        self.dec_t1_dense1 = Dense(64, activation='relu', kernel_regularizer=reg, name='t1_dec_dense1')
        self.dec_t1_dense2 = Dense(128, activation='relu', kernel_regularizer=reg, name='t1_dec_dense2')
        self.dec_t1_out = Dense(input_dim_t1, activation='linear', name='t1_dec_out')

        self.dec_flair_dense1 = Dense(64, activation='relu', kernel_regularizer=reg, name='flair_dec_dense1')
        self.dec_flair_dense2 = Dense(128, activation='relu', kernel_regularizer=reg, name='flair_dec_dense2')
        self.dec_flair_out = Dense(input_dim_flair, activation='linear', name='flair_dec_out')

        self.total_loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.recon_loss_tracker = tf.keras.metrics.Mean(name='recon_loss')
        self.kl_loss_tracker = tf.keras.metrics.Mean(name='kl_loss')

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def encode(self, x: tf.Tensor, which: str, training: bool = False):
        if which == 'T1':
            h = self.enc_t1_dense1(x)
            h = self.enc_t1_dropout(h, training=training)
            h = self.enc_t1_dense2(h)
            params = self.enc_t1_out(h)
        elif which == 'FLAIR':
            h = self.enc_flair_dense1(x)
            h = self.enc_flair_dropout(h, training=training)
            h = self.enc_flair_dense2(h)
            params = self.enc_flair_out(h)
        else:
            raise ValueError("which must be one of {'T1', 'FLAIR'}")

        z_mean, z_log_var = tf.split(params, num_or_size_splits=2, axis=-1)
        z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        z = z_mean + tf.exp(0.5 * z_log_var) * epsilon
        return z_mean, z_log_var, z

    def decode(self, z: tf.Tensor, which: str, training: bool = False):
        if which == 'T1':
            h = self.dec_t1_dense1(z)
            h = self.dec_t1_dense2(h)
            return self.dec_t1_out(h)
        if which == 'FLAIR':
            h = self.dec_flair_dense1(z)
            h = self.dec_flair_dense2(h)
            return self.dec_flair_out(h)
        raise ValueError("which must be one of {'T1', 'FLAIR'}")

    def call(self, inputs, training: bool = False):
        x_t1, x_flair = inputs
        _, _, z_t1 = self.encode(x_t1, 'T1', training=training)
        _, _, z_flair = self.encode(x_flair, 'FLAIR', training=training)
        x_rec_t1 = self.decode(z_t1, 'T1', training=training)
        x_rec_flair = self.decode(z_flair, 'FLAIR', training=training)
        return x_rec_t1, x_rec_flair

    def _unpack_data(self, data):
        if isinstance(data, tuple):
            inputs = data[0]
        else:
            inputs = data
        x_t1, x_flair = inputs
        return x_t1, x_flair

    def _compute_losses(self, x_t1, x_flair, training: bool):
        z_mean_t1, z_log_var_t1, z_t1 = self.encode(x_t1, 'T1', training=training)
        z_mean_flair, z_log_var_flair, z_flair = self.encode(x_flair, 'FLAIR', training=training)

        x_rec_t1 = self.decode(z_t1, 'T1', training=training)
        x_rec_flair = self.decode(z_flair, 'FLAIR', training=training)

        recon_t1 = tf.reduce_sum(tf.square(x_t1 - x_rec_t1), axis=1)
        recon_flair = tf.reduce_sum(tf.square(x_flair - x_rec_flair), axis=1)
        recon_loss = tf.reduce_mean(recon_t1 + recon_flair)

        kl_t1 = -0.5 * tf.reduce_sum(1 + z_log_var_t1 - tf.square(z_mean_t1) - tf.exp(z_log_var_t1), axis=1)
        kl_flair = -0.5 * tf.reduce_sum(1 + z_log_var_flair - tf.square(z_mean_flair) - tf.exp(z_log_var_flair), axis=1)
        kl_loss = tf.reduce_mean(kl_t1 + kl_flair)

        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

    def train_step(self, data):
        x_t1, x_flair = self._unpack_data(data)
        with tf.GradientTape() as tape:
            total_loss, recon_loss, kl_loss = self._compute_losses(x_t1, x_flair, training=True)
        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x_t1, x_flair = self._unpack_data(data)
        total_loss, recon_loss, kl_loss = self._compute_losses(x_t1, x_flair, training=False)
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def get_latent(self, x_t1: tf.Tensor, x_flair: tf.Tensor, use_mean: bool = True) -> tf.Tensor:
        z_mean_t1, _, z_t1 = self.encode(x_t1, 'T1', training=False)
        z_mean_flair, _, z_flair = self.encode(x_flair, 'FLAIR', training=False)
        return tf.concat([z_mean_t1, z_mean_flair], axis=-1) if use_mean else tf.concat([z_t1, z_flair], axis=-1)

    def reconstruct(self, x_t1: np.ndarray, x_flair: np.ndarray):
        x_t1_tensor = tf.convert_to_tensor(x_t1, dtype=tf.float32)
        x_flair_tensor = tf.convert_to_tensor(x_flair, dtype=tf.float32)
        return self([x_t1_tensor, x_flair_tensor], training=False)
