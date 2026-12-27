API reference
=============

Generated from the Python docstrings. The estimators share one constructor;
see :doc:`user/parameters` for every parameter with its default and meaning.

Estimators
----------

.. autoclass:: alloygbm.GBMRegressor
   :members: fit, predict, apply, shap_values, shap_interaction_values,
             feature_importances, save_model, load_model, save_artifact,
             artifact_bytes, predict_from_artifact, get_params, set_params

.. autoclass:: alloygbm.GBMClassifier
   :members: fit, predict, predict_proba, predict_log_proba, score,
             shap_values, shap_interaction_values, feature_importances

.. autoclass:: alloygbm.GBMRanker
   :members: fit, predict

.. autoclass:: alloygbm.MultiLabelGBMRanker
   :members: fit, predict, shap_values, shap_interaction_values,
             feature_importances, save_model, load_model

Validation splits
-----------------

.. autofunction:: alloygbm.purged_time_series_splits

.. autofunction:: alloygbm.purged_panel_splits

Metrics
-------

.. automodule:: alloygbm.evaluation
   :members:

.. autofunction:: alloygbm.evaluation.multiclass_log_loss

Training callbacks
------------------

.. automodule:: alloygbm.callbacks
   :members: CallbackEnv, record_evaluation

.. automodule:: alloygbm.integration.optuna
   :members:

Prediction intervals
--------------------

.. automodule:: alloygbm.conformal
   :members: SplitConformal, LoBoost

Experimental: grow-then-refine
------------------------------

See :doc:`user/refit`.

.. autoclass:: alloygbm.refit.RefitGBMRegressor
   :members: fit, predict

.. autoclass:: alloygbm.refit.RefitGBMClassifier
   :members: fit, predict, predict_proba
