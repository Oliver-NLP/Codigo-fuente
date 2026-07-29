from Base.Distribution import Distribution
from Base.Book import Book
import numpy as np                      # Manejo eficaz de arreglos
import pandas as pd                     # Uso de dataframes
from scipy.special import rel_entr      # Cálculo de la divergencia de kullback
import itertools as it                  # Manejo eficaz de combinaciones
import matplotlib.pyplot as plt         # Gráficos
import seaborn as sns                   # Manejo de gráficos
from collections.abc import Callable

class Similarity(Distribution):
    def __init__(self)-> None:
        """
        Hereda los métodos y atributos de la clase Distribution.
        """
        super().__init__()
   
    def kullback(self, P: np.ndarray, Q: np.ndarray):
        """
        Divergencia de Kullback entre dos vectores P y Q.

        Args:
            P (np.ndarray): Distribución de probabilidades P.
            Q (np.ndarray): Distribución de probabilidades Q.

        Returns:
            np.float: Divergencia de Kullback
        """
        return np.sum(rel_entr(P, Q))

    def divergence_JensenShannon(self, P: np.ndarray, Q: np.ndarray):
        """
        Divergencia de Jensen-Shannon entre dos vectores P y Q.

        Args:
            P (np.ndarray): Distribución de probabilidades P.
            Q (np.ndarray): Distribución de probabilidades Q.

        Returns:
            np.float: Divergencia de Jensen-Shannon
        """
        M = (P + Q)/2
        return(self.kullback(P, M) + self.kullback(Q, M))/2

    def distance_JensenShannon(self, P: np.ndarray, Q: np.ndarray):
        """
        Distancia de Jensen-Shannon entre dos vectores P y Q.

        Args:
            P (np.ndarray): Distribución de probabilidades P.
            Q (np.ndarray): Distribución de probabilidades Q.

        Returns:
            np.float: Distancia de Jensen-Shannon
        """
        return np.sqrt(self.divergence_JensenShannon(P, Q))
   
    def norma(self, vect: np.ndarray):
        """
        Norma de un vector.

        Args:
            vect (np.ndarray): Vector al que se le sacará la norma
       
        Returns:
            np.float: Norma del vector.
        """
        return np.sqrt(vect@vect)

    def similarity_cosine(self, vect1: np.ndarray, vect2: np.ndarray):
        """
        Similitud coseno entre par de vectores.

        Args:
            vect1 (np.ndarray): Primer vector.
            vect2 (np.ndarray): Segundo vector.
       
        Returns:
            np.float: Similitud coseno.
        """
        return (vect1*vect2).sum() / (self.norma(vect1)*self.norma(vect2))


    def distance_cosine(self, vect1: np.ndarray, vect2: np.ndarray):
        """
        Distancia coseno entre par de vectores.

        Args:
            vect1 (np.ndarray): Primer vector.
            vect2 (np.ndarray): Segundo vector.
       
        Returns:
            np.float: Distancia coseno.
        """
        return 1 - self.similarity_cosine(vect1.astype(float),vect2.astype(float))
   
    def matrix_distance(self, Names: list, distributions: np.ndarray, funct_distance: Callable):
        """
        Matriz de distancias.

        Args:
            Names (list of str): Lista con el nombre de las columnas y filas de la matriz cuadrada.
            distributions (np.ndarray): Distribuciones de cada novela.
            funct_distance (func): Función de distancia.

        Returns:
            pd.DataFrame: Matriz de distancias de las distribuciones.
        """
        size = len(Names)


        Matriz = pd.DataFrame(
            np.zeros((size, size)),
            columns=Names,
            index=Names
        )
        # se obtienen los valores de la matiz diagonal superior e inferior
        for w1, w2 in list(it.combinations([x for x in range(len(Names))],2)):
            dist = funct_distance(distributions[w1], distributions[w2])
            Matriz.loc[Names[w1],Names[w2]] = dist
            # dado que la distancia de c a b es igual a la distancia de b a c
            Matriz.loc[Names[w2],Names[w1]] = dist
        # se obtienen los valores de la diagonal
        for i in range(len(Names)):
            dist = funct_distance(distributions[i], distributions[i])
            Matriz.loc[Names[i],Names[i]] = dist
        return Matriz
   
    def show_matrix_similarity(self, matrix: pd.DataFrame, name_matrix: str, labels: list, att: str, fontsize: int=20) -> None:
        """
        Muestra la matriz de similitud.

        Args:
            matrix (pd.DataFrame): Data Frame que devuelve la función matrix_distance
            name_matrix (str): Tipo de matriz (implementadas actualmente hay coseno y jensen)
            labels (list of str): Etiquetas de las columnas y renglones de la matriz.
            att (str): Atributo de Token a evaluar.
            fontsize (int, optional): Tamaño de letra para las etiquetas y título.
        """
        plt.figure(figsize=(25, 25))
        sns.heatmap(matrix, annot=True, fmt=".5f", cmap="coolwarm", square=True, #vmin=0, vmax=1,
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={
                        "weight": "bold",
                        "color": "black"  
                    }
            )
        plt.title(f"Matriz de distancias {name_matrix} usando el atributo {att} en las diferentes novelas", fontsize=fontsize+5)
        plt.tick_params(axis='both', labelsize=fontsize-5)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
   
    def auto_similarity(self, choise_att: str, books_spaCy: Book):
        """
        Autosimilitud del atributo de Token, funciona para categorías gramaticales y dependencias.

        Args:
            choise_att (str): Atributo de Token a evaluar.
            books_spaCy (Book): Texto ya procesado por spaCy.
       
        Returns:
            list of tuple: Cada tupla contiene el nombre de la novela y sus distribuciones
        """
        distribution_categories = []
        # Encontramos las categorías gramaticales
        h_dist = self.distributionOnTime(books_spaCy, choise_att, is_narrative=True)
        # Convertimos la distribución de cada novela en un arreglo numpy para poder trabajar mejor
        for e, novel in enumerate(books_spaCy.mynovels):
            distribution_categories.append(np.array([i for i in h_dist[e].values()]))
        # Obtenemos los nombres de las novelas y sus respectivas distribuciones de categorías
        temp_att = list(zip(books_spaCy.mynovels, distribution_categories))
        # Obtenemos las matrices de similitud de jensen-shannon y coseno
        Matriz_Jensen_Shannon = self.matrix_distance(list(books_spaCy.mynovels), [y for x, y in temp_att], self.distance_JensenShannon)
        Matriz_Coseno = self.matrix_distance(list(books_spaCy.mynovels), [y for x, y in temp_att], self.distance_cosine)
        # Mostramos las matrices
        self.show_matrix_similarity(Matriz_Jensen_Shannon, 'Jensen-Shannon', [x for x in books_spaCy.mynovels], choise_att)
        self.show_matrix_similarity(Matriz_Coseno, 'coseno', [x for x in books_spaCy.mynovels], choise_att)
        return temp_att