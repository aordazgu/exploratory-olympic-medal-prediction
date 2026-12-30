"""Compare three holdouts with identical features and a fixed tree."""
from pathlib import Path
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

root = Path(__file__).resolve().parents[1]
from zipfile import ZipFile
with ZipFile(root / "data/athlete_events.zip") as archive:
    df = pd.read_csv(archive.open("athlete_events.csv"))
y = df.Medal.notna().astype(int)
splits = {
    "Random": train_test_split(df.index, stratify=y, test_size=.2, random_state=42),
    "New athletes": next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                         .split(df, groups=df.ID)),
    "2012–2016": (df.index[df.Year < 2012], df.index[df.Year >= 2012]),
}
a, b = splits["New athletes"]
assert set(df.ID.iloc[a]).isdisjoint(df.ID.iloc[b])
rows = []
for split, (train, test) in splits.items():
    assert set(train).isdisjoint(test) and len(train) + len(test) == len(df)
    for name, numeric, categorical in [
        ("Always medal", [], []),
        ("Athlete", ["Age", "Height", "Weight"], ["Sex"]),
        ("Context", ["Year"], ["NOC", "Season", "Sport"]),
    ]:
        if not numeric:
            pred = [1] * len(test)
        else:
            features = make_column_transformer(
                (SimpleImputer(strategy="median"), numeric),
                (OneHotEncoder(handle_unknown="ignore"), categorical))
            model = make_pipeline(features, DecisionTreeClassifier(
                max_depth=20, min_samples_leaf=5, min_samples_split=25,
                class_weight="balanced", random_state=42))
            model.fit(df.iloc[train], y.iloc[train])
            pred = model.predict(df.iloc[test])
            if split == "2012–2016" and name == "Context":
                names = model[0].get_feature_names_out()
                weights = model[1].feature_importances_
                by_field = pd.Series(weights, index=[
                    key.split("__", 1)[1].split("_")[0] for key in names
                ]).groupby(level=0).sum().sort_values(ascending=False)
                by_field.to_csv(root / "results/importance.csv", header=["importance"],
                                index_label="field", float_format="%.6f")
        actual = y.iloc[test]
        p, r, f, _ = precision_recall_fscore_support(actual, pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(actual, pred).ravel()
        assert tn + fp + fn + tp == len(test)
        rows.append(dict(split=split, model=name, n=len(test), precision=p,
                         recall=r, f1=f, tn=tn, fp=fp, fn=fn, tp=tp))
results = pd.DataFrame(rows)
print(results.to_string(index=False))
results.to_csv(root / "results/validation.csv", index=False, float_format="%.6f")
