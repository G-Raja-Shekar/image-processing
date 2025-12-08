# Convolutional Neural Networks (CNN)

## 1. What is CNN?
A Convolutional Neural Network (CNN or ConvNet) is a class of deep neural networks, most commonly applied to analyzing visual imagery. They are designed to automatically and adaptively learn spatial hierarchies of features from low-level to high-level patterns.

## 2. CNN vs Human Brain
CNNs are inspired by the biological processes in that the connectivity pattern between neurons resembles the organization of the animal visual cortex.
*   **Human Brain:** Individual cortical neurons respond to stimuli only in a restricted region of the visual field known as the receptive field. The receptive fields of different neurons partially overlap such that they cover the entire visual field.
*   **CNN:** Similarly, in a CNN, each neuron in a convolutional layer is connected only to a small region of the input volume (the receptive field). This allows the network to concentrate on local features before assembling them into larger patterns.

## 3. Convolution Operation
The convolution operation is the core building block of a CNN.
*   It involves taking a small matrix of numbers (called a kernel or filter) and passing it over the input image (sliding it across).
*   At every location, an element-wise matrix multiplication is performed and summed to produce a single value in the output feature map.
*   This process extracts features such as edges, corners, and textures.

## 4. Max Pooling
Pooling layers are used to reduce the spatial dimensions (width and height) of the input volume for the next convolutional layer.
*   **Max Pooling:** This is the most common type of pooling. It involves sliding a window (e.g., 2x2) over the input and taking the maximum value within that window.
*   **Purpose:** It reduces the computational load, memory usage, and the number of parameters, while also providing a form of translation invariance (making the network robust to small shifts in the input).

## 5. Flattening
Flattening is the process of converting the 2D matrix of features (from the final pooling or convolutional layer) into a 1D vector.
*   This vector is then fed into a fully connected neural network (Dense layers) for the final classification or regression task.
*   It serves as the bridge between the convolutional/pooling layers (feature extraction) and the fully connected layers (classification).
