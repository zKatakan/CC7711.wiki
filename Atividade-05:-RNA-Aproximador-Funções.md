# Objetivo
Nosso objetivo era buscar o melhor resultado de prevenções de um gráfico, que para isso precisávamos alterar a quantidade de neurônios da rede neural e, ao mesmo tempo, buscar a melhor quantidade de iterações para nosso modelo performar o melhor possível. Para descobrir o melhor resultado, fizemos uma repetição de 10 execuções do código-fonte, e aquele resultado que tiver menor valor da curva de erro seria considerado o melhor resultado.

# Código-fonte
```python
#pip install numpy matplotlib scikit-learn

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MaxAbsScaler

print('Carregando Arquivo de teste')
arquivo = np.load('teste5.npy') # coloque aqui o arquivo .npy para fazer os testes
x = arquivo[0]


scale= MaxAbsScaler().fit(arquivo[1])
y = np.ravel(scale.transform(arquivo[1]))


iteracoes = 15000 # modifique aqui a qntd de iterações que for necessário p/ o melhor resultado

for i in range(0, 10):
                                          # modifique aqui p/ decidir a melhor qntd de neurônios p/ sua rede neural
  regr = MLPRegressor(hidden_layer_sizes=(20,20),
                      max_iter=iteracoes,
                      activation='tanh', #{'identity', 'logistic', 'tanh', 'relu'},
                      solver='adam', #{‘lbfgs’, ‘sgd’, ‘adam’}
                      #loss_curve_ = 5, #se lbfgs
                      learning_rate = 'adaptive',
                      n_iter_no_change=iteracoes,
                      verbose=False)
  print('Treinando RNA')
  regr = regr.fit(x,y)



  print('Preditor')
  y_est = regr.predict(x)

  plt.figure(figsize=[14,7])

  #plot curso original

  plt.subplot(1,3,1)
  plt.title('Função Original')
  plt.plot(x,y,color='green')

  #plot aprendizagem

  plt.subplot(1,3,2)
  plt.title('Curva erro (%s)' % str(round(regr.best_loss_,5)))
  plt.plot(regr.loss_curve_,color='red')
  print(regr.best_loss_)

  #plot regressor
  plt.subplot(1,3,3)
  plt.title('Função Original x Função aproximada')
  plt.plot(x,y,linewidth=1,color='green')
  plt.plot(x,y_est,linewidth=2,color='blue')
  plt.show()
```

# Resultados
## Teste 1
![image](https://github.com/user-attachments/assets/19ce796b-24bf-4dd8-b12e-f036b88c9174)

## Teste 2
![image](https://github.com/user-attachments/assets/8c96aac2-1725-4840-8149-597b10cc90ef)

## Teste 3
![image](https://github.com/user-attachments/assets/118c8376-75a7-459a-a4b7-f62a5da461fa)

## Teste 4
![image](https://github.com/user-attachments/assets/571f20b8-1b0b-49ea-a315-d53811cc7945)

## Teste 5
![image](https://github.com/user-attachments/assets/41953d70-0cf2-4fd7-8a7c-3d433bce45e7)
