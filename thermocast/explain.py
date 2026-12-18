"""Optional development-only SHAP feature importance."""
import numpy as np
import pandas as pd
from thermocast.data import FEATURES


def save_explanations(model, dev, output):
    import shap
    from sklearn.linear_model import LinearRegression, Ridge
    # Background and explained samples use only development data.
    background = dev[FEATURES].sample(min(100, len(dev)), random_state=42)
    sample = dev[FEATURES].sample(min(200, len(dev)), random_state=43)
    if isinstance(model, (LinearRegression, Ridge)):
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.TreeExplainer(model, data=background)
    explanation = explainer(sample)
    values = np.asarray(explanation.values)
    pd.DataFrame({'Feature': FEATURES, 'Mean_Abs_SHAP': np.abs(values).mean(axis=0)}).sort_values('Mean_Abs_SHAP', ascending=False).to_csv(output / 'shap_importance.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shap.plots.bar(explanation, show=False)
    plt.tight_layout()
    plt.savefig(output / 'shap_importance.png', dpi=160, bbox_inches='tight')
    plt.close()
