FeedForward AI - Sentiment Classifier
This project is a prototype for a sentiment classification system that analyzes customer feedback text. The system follows a typical machine learning workflow: Natural Language Processing (NLP) preprocessing, converting text into numerical data, and training a simple neural network.

1. Text Preprocessing Steps
The TextCleaner class is designed to process raw text data step-by-step using the NLTK library. The goal is to clean and normalize the text, making it suitable for machine learning. The following steps are applied:

Lowercasing: All characters are converted to lowercase to ensure consistency.

Punctuation and Whitespace Removal: Punctuation marks are removed, and multiple spaces are reduced to a single space.

Tokenization: The text is split into a list of individual words, known as "tokens."

Stopword Removal: Common words that don't add much meaning (e.g., "the," "is," "a") are filtered out.

Lemmatization: Each word is reduced to its base or dictionary form (e.g., "running" becomes "run"), which helps in standardizing related words.

2. Bag of Words (BoW) Vector Construction
After preprocessing, the text must be converted into a numerical format that the neural network can interpret. The Bag of Words model accomplishes this using the CountVectorizer from the scikit-learn library.

How it's Built: The CountVectorizer first creates a vocabulary of all unique words from the training dataset.

Representation: Each document (customer feedback) is then represented as a numerical vector. The size of this vector is equal to the vocabulary size, and each value in the vector represents the frequency (count) of the corresponding word in that document. This model focuses on word frequency but disregards word order.

3. Neural Network Design
A simple feedforward neural network, built with the Keras API in TensorFlow, is used for sentiment classification. The architecture is designed to be straightforward yet effective.

Model Architecture:

Input Layer: A Dense layer with a size equal to the vocabulary size.

Hidden Layer: A Dense layer with 16 neurons and a ReLU (relu) activation function.

Output Layer: A Dense layer with 1 neuron and a Sigmoid (sigmoid) activation function. The sigmoid output, a value between 0 and 1, is interpreted as the probability of the feedback being positive.

Training Details:

Loss Function: binary_crossentropy

Optimizer: adam

Epochs: 20

Batch Size: 4