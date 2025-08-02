import numpy as np

#logistic regression classifier
class SpamClassifier:
    def __init__(self, learningRate = 0.1, iterations = 1000, threshold = 0.5):
        
        #learningRate is alpha, i.e. the step size for gradient descent
        #iterations is the number of iterations for gradient descent
        #threshold is the probability threshold for classifiying as spam

        self.learningRate = learningRate
        self.iterations = iterations
        self.threshold = threshold
        #stores the learned parameters (theta)
        self._weights = None
        #stores the bias term (theta_0)
        self._bias = None

    #calculates the sigmoid function
    def _sigmoid(self, z):
        #clip z to avoid overflow in exp function
        zClipped = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-zClipped))

    #this trains the logistic regression model using gradient descent
    def train(self, data):
        
        #data is a numpy array where the first column is the label (0 is ham, 1 is spam), and the remaining columns r features (either 0 or 1)
        
        nSamples, nFeaturesPlusLabel = data.shape
        nFeatures = nFeaturesPlusLabel - 1

        #labels
        y = data[:, 0]
        #features
        X = data[:, 1:]

        #initialise weights and bias (theta)
        self._weights = np.zeros(nFeatures)
        self._bias = 0

        #gradient descent
        for _ in range(self.iterations):
            #calculate linear combination: z = X * weights + bias
            linearModel = np.dot(X, self._weights) + self._bias
            #apply sigmoid function to get predictions/probabilities
            yPredicted = self._sigmoid(linearModel)

            #calculate gradients
            dw = (1 / nSamples) * np.dot(X.T, (yPredicted - y))
            db = (1 / nSamples) * np.sum(yPredicted - y)

            #update weights and bias
            self._weights -= self.learningRate * dw
            self._bias -= self.learningRate * db

        print(f"Training was complete after {self.iterations} iterations")
        print(f"Bias: {self._bias}")
        print(f"First few weights: {self._weights[:5]}")

    #this predicts class labels for the input data using the trained model, and returns a numpy array of predicated labels (i.e. 0 or 1)
    def predict(self, data):
        
        #data is a numpy array of features (nSamples x nFeatures)
        
        if self._weights is None or self._bias is None:
            raise Exception("Model not trained yet, so call train() first")

        linearModel = np.dot(data, self._weights) + self._bias
        yPredictedProbs = self._sigmoid(linearModel)

        #classify based on threshold
        yPredictedLabels = (yPredictedProbs >= self.threshold).astype(int)
        return yPredictedLabels

def create_classifier():
    classifier = SpamClassifier(learningRate=0.1, iterations=1500, threshold=0.5)
    if 'training_spam' in globals() and training_spam is not None:
         classifier.train(training_spam)
    else:
        print("Error: training_spam data not available for training")
    return classifier

classifier = create_classifier()
