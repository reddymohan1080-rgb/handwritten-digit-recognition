from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import to_categorical

def evaluate_models(ml_model,nn_model,x_test_flat,x_test,y_test):
    ml_preds=ml_model.predict(x_test_flat)
    ml_acc=accuracy_score(y_test,ml_preds)

    y_test_cat=to_categorical(y_test,10)
    nn_loss=nn_acc=nn_model.evaluate(x_test,y_test_cat)

    return ml_acc,nn_acc