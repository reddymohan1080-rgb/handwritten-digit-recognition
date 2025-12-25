def preprocess_data(x_train,x_test):
    x_train=x_train/255.0
    x_test=x_test/255.0

    x_train_flat=x_train.reshape(-1,28*28)
    x_test_flat=x_test.reshape(-1,28*28)

    return x_train,x_test,x_train_flat,x_test_flat