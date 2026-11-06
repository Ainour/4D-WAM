# Predicted Spatial-Future Anti-Collapse

Variant: `future_anticollapse_grid_pool_future_anti`.

The spatial flow model uses

\[
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,
\qquad v^*=\epsilon-x_0.
\]

It reconstructs the predicted clean future as

\[
\hat{x}_0=x_\sigma-\sigma\hat{v}
\]

and applies the existing off-diagonal cosine diversity loss and VICReg-style
token variance hinge to `hat{x}_0`. The noisy input is detached in this
auxiliary path, so gradients update the future predictor rather than the
future-target encoder.

Configuration:

```yaml
model:
  loss:
    lambda_spatial_future_diversity: 0.1
    lambda_spatial_future_variance: 0.05
    spatial_future_variance_target: 1.0
```

Setting both weights to `0.0` disables the new mechanism while retaining the
standard spatial-future flow-matching MSE. `use_spatial_future_cosine` is a
separate legacy velocity-to-clean-feature auxiliary term and remains disabled.
