from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score


def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    return model


def get_feature_importances(model, feature_names):
    importances = model.feature_importances_
    importance_dict = dict(zip(feature_names, importances))
    sorted_importance_dict = dict(
        sorted(importance_dict.items(), key=lambda item: item[1], reverse=True)
    )
    return sorted_importance_dict


def train_balanced_forest(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return {
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }