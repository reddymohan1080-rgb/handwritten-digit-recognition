from sklearn.linear_model import LogisticRegression

def train_ml_model(x_train_flat,y_train):
    model=LogisticRegression(max_iter=1000)
    model.fit(x_train_flat,y_train)
    return model