from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self, target_column):
        self.target_column = target_column

    def split_features_target(self, data):
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        return X,y

    def split_train_test(self, X, y):
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)