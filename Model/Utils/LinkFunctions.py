import numpy as np
from abc import ABC, abstractmethod
from typing import override

class LinkFunction(ABC):
    """
    Classe abstrata para funções de ligação em modelos lineares generalizados (GLM). 
    Esta classe define a interface que todas as funções de ligação devem implementar, 
    incluindo métodos para calcular a função de ligação, sua inversa, derivada e deviance correspondente. 
    Além disso, fornece um método estático para realizar a regressão linear ponderada iterativamente (IRLS).
    """
    def __init__(self, dist: str) -> None:
        self.dist = dist
    @abstractmethod
    def Link(self, mu: np.ndarray)->np.ndarray:
        pass
    @abstractmethod
    def Inverse(self, eta: np.ndarray)->np.ndarray:
        pass
    @abstractmethod
    def Derivative(self, mu: np.ndarray)->np.ndarray:
        pass
    @abstractmethod
    def Variance(self, mu: np.ndarray)->np.ndarray:
        pass
    @abstractmethod
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray)->np.ndarray:
        pass
    @staticmethod
    def IterativelyReweightedLeastSquares(X: np.ndarray, W: np.ndarray, z: np.ndarray, intercept: bool, L2: bool)->np.ndarray:
        """
        Método dos mínimos quadrados ponderados iterativos utilizado na atualização dos parâmetros do MLG. 
        """
        XtW = X.T * W
        A = XtW @ X
        b = XtW @ z
        if L2:
            diagonal_A = np.diag(A)
            if intercept and A.shape[0] > 1:
                scale = np.mean(diagonal_A[1:])
            else:
                scale = np.mean(diagonal_A)

            if not np.isfinite(scale) or scale <= 0.0:
                scale = 1.0

            lam = (1e-8) * scale
            reg = np.full(A.shape[0], lam, dtype=float)
            if intercept and A.shape[0] > 0:
                reg[0] = 0.0  

            A_reg = A
            A_reg[np.diag_indices_from(A_reg)] += reg
            A = A_reg
            
        return np.linalg.lstsq(A, b)[0]
        
class Logit(LinkFunction):
    def __init__(self, dist: str) -> None:
        super().__init__(dist)
    @override
    def Link(self,mu:np.ndarray)->np.ndarray:
        """
        Função de ligação da Binomial/Bernoulli, ligação Logit.
        """
        mu = np.clip(mu, 1e-10, 1-1e-10)
        return np.log(mu / (1.0-mu))
    @override
    def Inverse(self, eta: np.ndarray)->np.ndarray:
        """
        Inversa da função de ligação da binomial/bernoulli, ligação logit inversa.
        """
        eta = np.clip(eta, -30, 30)
        return 1/(1+np.exp(-eta))
    @override
    def Derivative(self, mu: np.ndarray)->np.ndarray:
        """
        Derivada da função de ligação da binomial/bernoulli, derivada ligação logit.
        """
        mu = np.clip(mu, 1e-10, 1-1e-10)
        return 1/(mu*(1-mu))
    @override
    def Variance(self, mu: np.ndarray)->np.ndarray:
        """
        Variância da função de ligação da binomial/bernoulli, função de variância pra ligação logit.
        """
        mu = np.clip(mu, 1e-10, 1-1e-10)
        return mu*(1-mu)
    @override
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Calcula a deviance para o modelo Logit.
        y_pred: array de previsões do modelo.
        y_true: array de valores reais.
        Returns:
            A deviance do modelo Logit (float).
        """

        epsilon = 1e-15
        cdf_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        deviance = -2 * np.sum(y_true * np.log(cdf_pred) + (1 - y_true) * np.log(1 - cdf_pred))
        
        return deviance

class Inverse(LinkFunction):
    def __init__(self, dist: str) -> None:
        super().__init__(dist)
    @override    
    def Link(self, mu: np.ndarray)->np.ndarray:
        """
        Função de ligação da Gamma, ligação inversa.
        """
        mu = np.clip(mu, 1e-10, None)
        return 1/mu
    @override
    def Inverse(self, eta: np.ndarray)->np.ndarray:
        """
        Inversa da função de ligação da Gamma, ligação inversa inversa.
        """
        eta = np.clip(eta, 1e-10, None)
        return 1/eta
    @override
    def Derivative(self, mu: np.ndarray)->np.ndarray:
        """
        Derivada da função de ligação da Gamma, derivada ligação inversa.
        """
        mu = np.clip(mu, 1e-10, None)
        return -1/mu**2
    @override
    def Variance(self, mu: np.ndarray)->np.ndarray:
        """
        Função de variância para a ligação inversa.
        Variância da função de ligação da Gamma, função de variância pra ligação inversa.
        """
        mu = np.clip(mu, 1e-10, None)
        return mu**2
    @override
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray)->np.floating:
        """
        Calcula a deviance para o modelo Inverso.
        y_pred: array de previsões do modelo.
        y_true: array de valores reais.
        Returns:
            A deviance do modelo Inverso (float).
        """
        if np.any(y_pred <= 0):
            raise ValueError("As previsões devem ser estritamente positivas para o modelo Inverso.")
        if np.any(y_true <= 0):
            raise ValueError("A distribuição gamma não admite valores iguais a 0. ")
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, None)
        
        Deviance = 2 * np.sum( -np.log(y_true / y_pred) + (y_true - y_pred) / y_pred)

        return Deviance

class InverseLog(LinkFunction):
    def __init__(self, dist: str) -> None:
        super().__init__(dist)

    @override
    def Link(self, mu: np.ndarray) -> np.ndarray:
        """
        Função de ligação Log Gamma. 
        """
        mu = np.clip(mu, 1e-10, None)
        return np.log(mu)

    @override
    def Inverse(self, eta: np.ndarray) -> np.ndarray:
        """
        Função de ligação inversa da Log Gamma.
        """
        eta = np.clip(eta, -35, 20)
        return np.exp(eta)

    @override
    def Derivative(self, mu: np.ndarray) -> np.ndarray:
        """
        Derivada da função de ligação da Log Gamma
        """
        mu = np.clip(mu, 1e-10, None)
        return 1 / mu

    @override
    def Variance(self, mu: np.ndarray) -> np.ndarray:
        """
        Variância da função de ligação da Log Gamma.
        """
        mu = np.clip(mu, 1e-10, None)
        return mu ** 2

    @override
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.floating:
        """
        Deviance da função de ligação Log Gamma.
        """
        if np.any(y_true <= 0):
            raise ValueError("A distribuição gamma não admite valores menores ou iguais a 0.")
        y_pred = np.clip(y_pred, 1e-15, None)
        return 2 * np.sum(-np.log(y_true / y_pred) + (y_true - y_pred) / y_pred)

class Identity(LinkFunction):
    def __init__(self, dist: str) -> None:
        super().__init__(dist)
    @override
    def Link(self, mu: np.ndarray)->np.ndarray:
        return mu
    @override
    def Inverse(self, eta: np.ndarray)->np.ndarray:
        return eta
    @override
    def Derivative(self, mu: np.ndarray)->np.ndarray:
        return np.ones(len(mu))
    @override
    def Variance(self, mu: np.ndarray)->np.ndarray:
        """
        Variância da função de ligação da identidade, função de variância pra ligação identidade.
        """
        return np.ones(len(mu))
    @override
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray)->np.floating:
        """
        Calcula o erro quadrático médio entre as previsões e os valores reais, que na prática é a deviance escalonada.
        y_pred: array de previsões do modelo.
        y_true: array de valores reais.
        Returns:
            O erro quadrático (float).
        """
        return np.sum((y_pred - y_true) ** 2)

class Log(LinkFunction):
    def __init__(self, dist: str) -> None:
        super().__init__(dist)
    @override
    def Link(self, mu: np.ndarray)->np.ndarray:
        """
        Função de ligação da Poisson, ligação logarítmica.
        """
        mu = np.clip(mu, 1e-10, None)
        return np.log(mu)
    @override
    def Inverse(self, eta: np.ndarray)->np.ndarray:
        """
        Inversa da função de ligação da Poisson, ligação logarítmica inversa.
        """
        eta = np.clip(eta, -35, 20)
        return np.exp(eta)
    @override
    def Derivative(self, mu: np.ndarray)->np.ndarray:
        """
        Derivada da função de ligação da Poisson, derivada ligação logarítmica.
        """
        mu = np.clip(mu, 1e-10, None)
        return 1/mu
    @override
    def Variance(self, mu: np.ndarray)->np.ndarray:
        """
        Função de variância para a ligação logarítmica.
        """
        return np.clip(mu, 1e-10, None)
    @override
    def Deviance(self, y_pred: np.ndarray, y_true: np.ndarray)->np.floating:    
        """
        Calcula a deviance para o modelo Logarítmico.
        y_pred: array de previsões do modelo.
        y_true: array de valores reais.
        Returns:
            A deviance do modelo Logarítmico (float).
        """
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, None)

        terms = np.zeros_like(y_true, dtype=float)
        mask = y_true > 0
        terms[mask] = (
            y_true[mask] * np.log(y_true[mask] / y_pred[mask])
        )

        Deviance = 2*np.sum(terms - (y_true - y_pred))

        return Deviance
