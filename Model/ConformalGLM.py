from GLM import GLMBase
import numpy as np
from sklearn.model_selection import train_test_split
class ConformalGLM(GLMBase):
    """
    Class do GLM com predição conforme. Utiliza a técnica de _split conformal_ para geração dos intervalos na calibração. Gera intervalos simétricos centrados na previsão f(x).
    
    Parâmetros próprios:
    ---
    alpha: float : 1-alpha corresponde a probabilidade do valor real estar dentro do intervalo estimado. Para alpha=1.0 degenera num GLM tradicional.
    
    Parâmetros da superclasse:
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

    "gammaLog": distribuição gamma com a ligação Log

    Métodos:
    ---

    train_calibration_test_split(X: np.ndarray, y:np.ndarray, test_size: float = 0.2, calibration_size: float = 0.2, random_state: int | None = None, stratify=None)->tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]  
    Devolve os conjuntos de treino, calibração e teste a partir dos dados originais.

    fit(X: np.ndarray, y:np.ndarray)->None
    
    predict(X: np.ndarray)->np.ndarray

    """
    @staticmethod
    def train_calibration_test_split(X, y, test_size: float = 0.2, calibration_size: float = 0.2, random_state: int | None = None, stratify=None):
        """
        Divide os dados em treino, calibração e teste.

        Parâmetros
        ----------
        X : array-like
            Variáveis explicativas.
        y : array-like
            Variável resposta.
        test_size : float, default=0.2
            Fração dos dados reservada para teste.
        calibration_size : float, default=0.2
            Fração dos dados reservada para calibração.
        random_state : int or None, default=None
            Semente para reprodutibilidade.
        stratify : array-like or None, default=None
            Rótulos usados para preservar proporções entre os conjuntos.
            Útil, por exemplo, em classificação com classes desbalanceadas.

        Retorno
        -------
        X_train, X_cal, X_test, y_train, y_cal, y_test
            Conjuntos de treino, calibração e teste.
        """
        if not 0 < test_size < 1:
            raise ValueError("test_size deve estar entre 0 e 1.")

        if not 0 < calibration_size < 1:
            raise ValueError("calibration_size deve estar entre 0 e 1.")

        if test_size + calibration_size >= 1:
            raise ValueError(
                "A soma de test_size e calibration_size deve ser menor que 1."
            )

        X_train_cal, X_test, y_train_cal, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

        stratify_train_cal = None
        if stratify is not None:
            stratify_train_cal, _ = train_test_split(
                stratify,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify,
            )

        cal_fraction_remaining = calibration_size / (1 - test_size)

        X_train, X_cal, y_train, y_cal = train_test_split(
            X_train_cal,
            y_train_cal,
            test_size=cal_fraction_remaining,
            random_state=random_state,
            stratify=stratify_train_cal,
        )

        return X_train, X_cal, X_test, y_train, y_cal, y_test
    
    def __init__(self, dist: str | None = None, fit_intercept: bool = True, alpha: float = 0.1, verbose: bool = False, max_iter: int = 200, tol: float = 1e-10, num_ensaios: int = 30, L2: bool = False)->None:
        super().__init__(dist=dist, fit_intercept=fit_intercept, verbose=verbose, max_iter=max_iter, tol=tol, num_ensaios=num_ensaios, L2=L2)
        if alpha >1 or alpha <0:
            raise ValueError("O valor de alfa deve estar em [0,1]! ")
        self.alpha = alpha
        self.quant_hat = None
        self.cal_scores = None

    def fit(self, X_train, y_train, X_cal, y_cal)->None:
        """
        Método de treino. Chama o treino da superclasse automaticamente e depois faz a calibração.
        """ 
        super().fit(X_train, y_train)
        if len(X_cal)==0 or len(y_cal) == 0:
            raise ValueError("Conjuntos de calibração vazios. ")
        self.__calibrate(X_cal, y_cal)

    def __calibrate(self, X, y)->None:
        if self.dist == "ber":
            self.cal_scores = self.__ClaScore(X, y)
        else:
            if self.dist == "poiss" or self.dist == "gamma":
                self.cal_scores = self.__RegScore(X, y, True)
            else:
                self.cal_scores = self.__RegScore(X, y, False)
        
        n = len(self.cal_scores)
        if self.alpha == 1.0:
            self.quant_hat = 0
        else:
            k = int(np.ceil((n+1)*(1-self.alpha)))
            index = min(max(k-1,0),n-1)
            scores_sort = np.sort(self.cal_scores)
            self.quant_hat = float(scores_sort[index])

    def conformal_predict(self, X)->tuple[np.ndarray, np.ndarray] | tuple | np.ndarray:
        """
        Método de previsão. Devolve um vetor de tuplas para alpha<1.0 onde a primeira componente é o infimo e a segunda o supremo do intervalo previsto pelo modelo. Quando alpha=1.0 retorna os limites superiores e inferiores iguais.
        """
        if self.cal_scores is None or self.quant_hat is None:
            raise Exception("Você deve treinar o modelo antes! ")
        if self.dist == "ber":
            return self.__ClaPredict(X)
        y_pred = super().predict(X)
        q = self.quant_hat * np.sqrt(self.ligacao.Variance(y_pred))
        inf = y_pred - q
        if self.dist == "poiss" or self.dist == "gamma":
            inf = np.maximum(0, inf)
        sup = y_pred + q
        return (inf, sup)

    def __ClaPredict(self, X: np.ndarray)->tuple:
        p1 = super().predict_proba(X)
        s1 = 1-p1
        s0 = p1
        sets = []
        for c0, c1 in zip(s0 <= self.quant_hat, s1 <= self.quant_hat):
            classes = []
            if c0:
                classes.append(0)
            if c1:
                classes.append(1)
            sets.append(tuple(classes))
        return tuple(sets)
    
    def __RegScore(self, X, y, normalizado: bool)->np.ndarray:
        y_pred = super().predict(X)
        if normalizado:
            return np.abs(y_pred - y)/np.sqrt(self.ligacao.Variance(y_pred))
        else:
            return np.abs(y_pred - y)
    
    def __ClaScore(self, X, y)->np.ndarray:
        y_pred = super().predict_proba(X)
        return np.where(y==1, 1.0-y_pred, y_pred)
