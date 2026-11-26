import numpy as np
from Utils.LinkFunctions import *
from Utils.Adhesion import *
class GLMBase:
    """
    Classe do GLM base sem predição conforme. Utiliza uma heurística para escolher a distribuição da resposta automaticamente.
    Também contém detalhes do teste de aderência da distribuição escolhida no atributo self.aderencia.

    Atributos:
    ---
    aderencia: dict: dicionário com o valor da estatística utilizada no teste de p-valor observado.
    
    carleman: bool: status da condição de carleman.
    
    ligacao: função: A função de ligação escolhida, podendo assumir a identidade, inversa, logit e logarítmica.

    Parâmetros:
    ---
    fit_intercept: bool : Intercepto b no preditor linear
    verbose: bool : Verbosidade do modelo
    max_iter: int : número máximo de iterações do modelo
    tol: float : Tolerância para a mudança de valor na função de perda escolhida
    dist: str : Distribuição da variável resposta, distribuições possíveis ->
    
    "norm": distribuição normal

    "ber": distribuição bernoulli

    "poiss": distribuição poisson

    "gamma": distribuição gamma

    "gammaLog": distribuição gamma com ligação Log

    Métodos:
    ---
    
    fit(X: np.ndarray, y:np.ndarray)->None
    
    predict(X: np.ndarray)->np.ndarray
    
    predict_proba(X: np.ndarray)->np.ndarray
    """

    def __init__(self, dist: str | None = None, fit_intercept: bool = True, verbose: bool = False, 
                 max_iter: int = 200, tol: float = 1e-10, num_ensaios: int = 30, random_state: int = 0, L2: bool = False):
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.max_iter = max_iter
        self.tol = tol
        self.dist = None if dist == None else dist
        self.ligacao = None
        self.num_ensaios = num_ensaios
        self.L2 = L2
        np.random.seed(random_state)
    def __IdentificaDist(self, y: np.ndarray)->None:
        if not AdhesionTest.CarlemanCriteria(y):
            self.carleman = False
            print("Condição de carleman não satisfeita, momentos podem não determinar unicamente a distribuição. ")
        else:
            self.carleman = True
        if self.dist is None:
            stats = AdhesionTest.ChooseDist(y)
            self.dist = stats["dist"]
            if self.verbose:
                print(f"Distribuição {stats["dist"]} escolhida automaticamente. ")
        if self.dist == "poiss":
            test = Poiss()
        elif self.dist == "ber":
            test = Binom()
        elif self.dist == "gamma" or self.dist == "gammaLog":
            test = Gamma()
        elif self.dist == "norm":
            test =  Norm()
        if len(y)>100:
            p = []
            ad = []
            for i in range(self.num_ensaios):
                y_n = np.random.choice(y, size=100)
                dictdados = self.__Aderencia(y_n, test)
                p.append(dictdados["p-valor"])
                ad.append(dictdados["estatistica"])
                if self.verbose:
                    print(f"Iteração {i+1} do teste de aderência para a distribuição {self.dist} com p-valor {p[i]:.4f} e estatística {ad[i]:.4f}")
            self.aderencia = {
                "estatistica": np.mean(ad),
                "p-valor": np.mean(p)
            }
        else:
            self.aderencia = self.__Aderencia(y, test)
    
    def __Aderencia(self, y:np.ndarray, test: AdhesionTest)->dict:
        return test.Adhesion(y)
    
    def fit(self, X: np.ndarray, y:np.ndarray)->None:
        """
        Método de treino. Seleciona a distribuição da resposta automaticamente caso não seja passada no construtor.
        """
        if not self.dist or self.num_ensaios != 30:
            self.__IdentificaDist(y)
        if self.fit_intercept:
            X = np.c_[np.ones(X.shape[0]), X]
        _, features = X.shape
        if self.dist == "poiss":
            self.ligacao = Log(self.dist)
        elif self.dist == "ber" or self.dist == "bin":
            self.ligacao = Logit(self.dist)
        elif self.dist == "gammaLog":
            self.ligacao = InverseLog(self.dist)
        elif self.dist == "gamma":
            self.ligacao = Inverse(self.dist)
        elif self.dist == "norm":
            self.ligacao =  Identity(self.dist)
        else:
            raise ValueError("Distribuição desconhecida")
        eta = self.ligacao.Link(self.__mu_inicial(y, self.dist))
        self.beta = np.linalg.lstsq(X, eta, rcond=None)[0]
        self.__fit(X, y, self.ligacao)
    
    def __fit(self, X:np.ndarray, y: np.ndarray, ligacao: LinkFunction)->None:
        for i in range(self.max_iter):
            eta = X @ self.beta
            mu = ligacao.Inverse(eta)
            W = 1/(ligacao.Variance(mu)*(ligacao.Derivative(mu)**2))
            z = eta + (y-mu)*ligacao.Derivative(mu)
            self.beta = LinkFunction.IterativelyReweightedLeastSquares(X,W,z,self.fit_intercept, self.L2)
            previous = ligacao.Deviance(mu, y)
            nmu = ligacao.Inverse(X @ self.beta)
            current = ligacao.Deviance(nmu, y)
            if np.abs(previous - current) <= self.tol*(np.abs(previous) + 1.0):
                if self.verbose:
                    print(f"Modelo convergiu na iteração {i} com Deviance {current:.4f}")
                return 
            previous = current
        if self.verbose:
            print(f"Modelo parou na iteração {i} com Deviance {current:.4f}")
    
    def predict(self, X: np.ndarray, thresold: float = 0.5)->np.ndarray:
        """
        Método de previsão. Devolve um array de previsões.
        """
        if self.beta is None or self.ligacao is None:
            raise Exception("Você não treinou o modelo!")
        if self.dist == "ber":
            return (self.predict_proba(X) >= thresold).astype(int)
        if self.fit_intercept:
            X = np.c_[np.ones(X.shape[0]), X]
        eta = X @ self.beta
        return self.ligacao.Inverse(eta)
    
    def predict_proba(self, X:np.ndarray)->np.ndarray:
        """
        Método de previsão de probabilidades. Só pode ser usando quando a distribuição escolhida é bernoulli.
        """
        if self.dist != "ber":
            raise Exception("Método só pode ser usado para distribuição bernoulli! ")
        if self.beta is None or self.ligacao is None:
            raise Exception("Você não treinou o modelo!")
        if self.fit_intercept:
            X = np.c_[np.ones(X.shape[0]), X]
        eta = X @ self.beta
        probs = self.ligacao.Inverse(eta)
        return probs
    
    def __mu_inicial(self, y: np.ndarray, dist: str) -> np.ndarray:
        if dist == "poiss":
            return y + 0.1
        if dist == "ber":
            return (y + 0.5) / 2
        if dist == "gamma":
            return np.maximum(y, 1e-3)
        return y.astype(float)
