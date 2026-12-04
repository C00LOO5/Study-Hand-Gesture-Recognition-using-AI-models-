"""Keras model architecture builders extracted identically from training_eval.ipynb."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import tensorflow as tf


def transformer_encoder(
    inputs: tf.Tensor,
    head_size: int,
    num_heads: int,
    ff_dim: int,
    dropout: float = 0.1,
) -> tf.Tensor:
    """Transformer encoder block with residual connections and LayerNormalization."""
    import tensorflow as tf

    x = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(
        inputs, inputs
    )
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    x = tf.keras.layers.Dense(ff_dim, activation="relu")(res)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res


def build_cnn_2(
    input_shape: tuple[int, int] = (21, 2),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build regularized 1D CNN classifier (Cell 1 of training_eval.ipynb)."""
    import tensorflow as tf

    cfg = cfg or {}
    l2_reg = cfg.get("l2_reg", 0.01)
    dropout = cfg.get("dropout", 0.3)
    arch = cfg.get("cnn_2", {})
    return tf.keras.models.Sequential(
        [
            tf.keras.layers.Conv1D(
                arch.get("conv1_filters", 64),
                kernel_size=arch.get("kernel_size", 3),
                activation="relu",
                input_shape=input_shape,
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.MaxPooling1D(pool_size=arch.get("pool_size", 2)),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Conv1D(
                arch.get("conv2_filters", 128),
                kernel_size=arch.get("kernel_size", 3),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(
                arch.get("dense_units", 128),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )


def build_cnn_lstm_2(
    input_shape: tuple[int, int] = (21, 2),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build hybrid CNN-LSTM classifier (Cell 3 of training_eval.ipynb)."""
    import tensorflow as tf

    cfg = cfg or {}
    l2_reg = cfg.get("l2_reg", 0.01)
    dropout = cfg.get("dropout", 0.3)
    arch = cfg.get("cnn_lstm_2", {})
    lstm_units = arch.get("lstm_units", 64)
    return tf.keras.models.Sequential(
        [
            tf.keras.layers.Conv1D(
                arch.get("conv1_filters", 64),
                kernel_size=arch.get("kernel_size", 3),
                activation="relu",
                input_shape=input_shape,
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.MaxPooling1D(pool_size=arch.get("pool_size", 2)),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Conv1D(
                arch.get("conv2_filters", 128),
                kernel_size=arch.get("kernel_size", 3),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.LSTM(lstm_units, return_sequences=True),
            tf.keras.layers.LSTM(lstm_units),
            tf.keras.layers.Dense(
                arch.get("dense_units", 128),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )


def build_cnn_transformer_2(
    input_shape: tuple[int, int] = (21, 2),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build hybrid CNN-Transformer classifier (Cell 5 of training_eval.ipynb)."""
    import tensorflow as tf

    cfg = cfg or {}
    l2_reg = cfg.get("l2_reg", 0.01)
    dropout = cfg.get("dropout", 0.3)
    arch = cfg.get("cnn_transformer_2", {})

    inputs = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.Conv1D(
        arch.get("conv1_filters", 64),
        kernel_size=arch.get("kernel_size", 3),
        activation="relu",
    )(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=arch.get("pool_size", 2))(x)
    x = tf.keras.layers.Conv1D(
        arch.get("conv2_filters", 128),
        kernel_size=arch.get("kernel_size", 3),
        activation="relu",
    )(x)
    x = transformer_encoder(
        x,
        head_size=arch.get("head_size", 64),
        num_heads=arch.get("num_heads", 4),
        ff_dim=arch.get("ff_dim", 128),
        dropout=arch.get("transformer_dropout", 0.1),
    )
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(
        arch.get("dense_units", 128),
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
    )(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.models.Model(inputs, outputs)


def build_lstm_2(
    input_shape: tuple[int, int] = (21, 2),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build stacked LSTM classifier (Cell 7 of training_eval.ipynb)."""
    import tensorflow as tf

    cfg = cfg or {}
    l2_reg = cfg.get("l2_reg", 0.01)
    dropout = cfg.get("dropout", 0.3)
    arch = cfg.get("lstm_2", {})
    return tf.keras.models.Sequential(
        [
            tf.keras.layers.LSTM(
                arch.get("lstm1_units", 128),
                return_sequences=True,
                input_shape=input_shape,
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.LSTM(arch.get("lstm2_units", 64)),
            tf.keras.layers.Dense(
                arch.get("dense_units", 128),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )


def build_3d_cnn(
    input_shape: tuple[int, int, int, int] = (21, 2, 1, 1),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build 3D CNN classifier (Cell 9 of training_eval.ipynb)."""
    import tensorflow as tf

    cfg = cfg or {}
    l2_reg = cfg.get("l2_reg", 0.01)
    dropout = cfg.get("dropout", 0.3)
    arch = cfg.get("3d_cnn", {})
    ksize = tuple(arch.get("kernel_size", (2, 2, 2)))
    psize = tuple(arch.get("pool_size", (1, 1, 1)))

    inputs = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.Conv3D(
        arch.get("conv1_filters", 64), kernel_size=ksize, activation="relu", padding="same"
    )(inputs)
    x = tf.keras.layers.MaxPooling3D(pool_size=psize)(x)
    x = tf.keras.layers.Conv3D(
        arch.get("conv2_filters", 128), kernel_size=ksize, activation="relu", padding="same"
    )(x)
    x = tf.keras.layers.MaxPooling3D(pool_size=psize)(x)
    x = tf.keras.layers.GlobalAveragePooling3D()(x)
    x = tf.keras.layers.Dense(
        arch.get("dense_units", 128),
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
    )(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.models.Model(inputs, outputs)


def build_vit(
    input_shape: tuple[int, int] = (21, 2),
    num_classes: int = 34,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build Vision Transformer classifier over 21 landmark patches (Cell 13)."""
    import tensorflow as tf

    cfg = cfg or {}
    arch = cfg.get("vit", {})
    embed_dim = arch.get("embed_dim", 128)
    num_layers = arch.get("num_layers", 6)
    num_heads = arch.get("num_heads", 4)
    ff_dim = arch.get("ff_dim", 128)

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Reshape((input_shape[0], input_shape[1]))(inputs)
    x = tf.keras.layers.Dense(embed_dim)(x)

    pos_emb = tf.keras.layers.Embedding(input_dim=input_shape[0], output_dim=embed_dim)(
        tf.range(input_shape[0])
    )
    x = x + pos_emb

    for _ in range(num_layers):
        attn = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
        x = tf.keras.layers.LayerNormalization()(x + attn)
        ff = tf.keras.layers.Dense(ff_dim, activation="relu")(x)
        x = tf.keras.layers.LayerNormalization()(x + ff)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


ARCHITECTURE_BUILDERS: dict[str, Callable[..., tf.keras.Model]] = {
    "cnn_2": build_cnn_2,
    "cnn_lstm_2": build_cnn_lstm_2,
    "cnn_transformer_2": build_cnn_transformer_2,
    "lstm_2": build_lstm_2,
    "3d_cnn": build_3d_cnn,
    "vit": build_vit,
}


def build_model(
    model_name: str,
    num_classes: int = 34,
    input_shape: tuple[int, ...] | None = None,
    cfg: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Instantiate a registered DL gesture model by name."""
    if model_name not in ARCHITECTURE_BUILDERS:
        available = ", ".join(sorted(ARCHITECTURE_BUILDERS))
        raise ValueError(f"Unknown architecture '{model_name}'. Available: {available}")
    default_shape = (21, 2, 1, 1) if model_name == "3d_cnn" else (21, 2)
    shape = input_shape or default_shape
    return ARCHITECTURE_BUILDERS[model_name](input_shape=shape, num_classes=num_classes, cfg=cfg)
