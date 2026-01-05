# dl2simple_neural_network
A from-scratch implementation of linear regression (y = wx + b) using PyTorch tensors and autograd. The project focuses on understanding gradient descent, loss minimization, and model behavior, with visualization and interactive prediction support.
def get_data():
  train_X = np.array([1.2, 3.5, 4.8, 6.1, 7.9, 9.0, 10.4, 11.7, 13.3, 14.6, 15.8, 17.2, 18.9, 20.1, 21.4, 22.6, 24.0, 25.3])
  train_Y  = np.array([0.5, 1.8, 2.6, 3.9, 5.1, 6.4, 7.7, 8.2, 9.6, 10.9, 12.3, 13.5, 14.8, 16.1, 17.4, 18.6, 19.9, 21.2])
  dtype =torch.FloatTensors
  X = Variable(torch.from_numpy(train_x).dtype,requires_grad= False).view(17,1)
  Y = Variable(torch.from_numpy(train_y).dtype,requires_grad= False)
  return X,Y
  def get_weights():
   w=  Variable(torch.randn(1),requires_grad = True)
   b= Variable(torch.randn(1),requires_grad= True)
   return w,b
   def simple_network(x):
  y_pred= torch.matmul(x,w)+b
  return y_pred
def loss_function(y,y_pred):
  c = (y-y_pred).pow(2).sum()
  for param in [w,b]:
    if not  param.grad is None:
      param.grad.data.zero_()
  loss.backward()
  return loss.data[0]
  def optimise(learning_rate):
  w.data -= learning_rate * w.grad.data
  b.data -= learning_rate * b.grad.data
  import numpy as np
import torch
from torch.autograd import Variable

# Redefine loss_function here to fix the error, it will override the previous definition
def loss_function(y, y_pred):
  # Calculate the loss as a PyTorch tensor
  current_loss_tensor = (y - y_pred).pow(2).sum()
  
  # Clear gradients for global w and b before computing new gradients
  # The original functions use global w and b, so we refer to them here.
  global w, b 
  for param in [w, b]:
    if param.grad is not None:
      param.grad.data.zero_()
  
  # Perform backpropagation on the tensor
  current_loss_tensor.backward()
  
  # Return the scalar value for printing and further calculations
  return current_loss_tensor.item() 

learning_rate = 0.0001

x, y = get_data()
w, b = get_weights()

for i in range(500):
    # The simple_network function (defined in vxEnVH2qNizu) uses global w and b, 
    # so the call simple_network(x) is consistent with its definition.
    y_pred = simple_network(x)
    
    loss = loss_function(y, y_pred) # This now calls the redefined loss_function

    if i % 50 == 0:
        print(f"Iteration {i}, Loss: {loss:.4f}")

  
    optimise(learning_rate)
    import matplotlib.pyplot as plt
plt.scatter(x.data.numpy(), y.data.numpy())
plt.title("Simple linear  Regression ")
plt.xlabel("x")
plt.ylabel("y")
plt.plot(x.data.numpy(), y_pred.data.numpy(), 'r', label='Fitted line')
plt.legend()
plt.show()
