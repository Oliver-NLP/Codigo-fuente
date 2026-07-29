from Base.Similarity import Similarity
from Base.Book import Book
import numpy as np                      # Manejo eficaz de arreglos
import random                           # Números aletorios
from collections import Counter         # Conteo de ocurrencias
import os                               # Manejo de carpetas y archivos
import pandas as pd                     # Uso de dataframes
import matplotlib.pyplot as plt         # Gráficos
import matplotlib.cm as cm              # mapas de color
from Base.metodos_utiles import list_path_text
from collections.abc import Callable

class Scalability(Similarity):
    def __init__(self):
        """
        Hereda los métodos y atributos de la clase Similarity.
        """
        super().__init__()
       
    def distribution_sents(self, solicitud_sent: int, narrative: list) -> np.ndarray:
        """
        Devuelve un vector con el total de oraciones que se deben tomar por capítulo de la novela para tener
        una muestra.

        Args:
            solicitud_sent (int): Total de oraciones que se desean en la muestra.
            narrative (list of Sent_token): Lista con las oraciones de narrativa de la novela, cada elemento
            en la lista son las oraciones del i-ésimo capítulo correspondiente.

        Returns:
            disp (np.ndarray): Arreglo con el total de oraciones que se debe tomar por capítulo para obtener la muestra.
        """
        tot_chapt = [len(x) for x in narrative]     # Total de oraciones por capítulo en la novela
        flag = np.ones(len(tot_chapt))              # Bandera para saber si hay oraciones disponibles en el capítulo
        disp = np.zeros(len(flag))                  # Inicializa el arreglo con la misma cantidad de capítulos
        if solicitud_sent < sum(tot_chapt):
            ent = solicitud_sent//len(flag)         # Parte entera de las oraciones por capítulo para estar balanceado
            for a in range(len(flag)):              # Recorriendo los capítulos
                if ent > tot_chapt[a]:              
                    flag[a] = 0                     # La bandera de ese capítulo se pone en 0 para indicar que no hay
                    disp[a] = tot_chapt[a]          # más oraciones y se coloca el máximo de oraciones de este capítulo
                else:
                    disp[a] += ent                  
            falta = solicitud_sent - sum(disp)      # Número de oraciones que falta para tener las oraciones solicitadas
            while falta > 0:
                able = np.nonzero(flag)[0]          # ïndice de capítulos que aún tienen oraciones disponibles
                for a in able:
                    if falta <= 0:
                        break                       # Rompe el ciclo for si ya se tienen todas las oraciones          
                    if disp[a]+1 > tot_chapt[a]:    
                        flag[a] = 0
                    else:
                        disp[a] += 1
                        falta -= 1
        else:                                       # En caso de que pidan mas oraciones de las disponibles en la novela
            disp = tot_chapt                        # Se entregan todas las que hay
        return disp                                 # Arreglo con las oraciones por capítulo para obtener la muestra de solicitud_sent oraciones.
   
    def sample_novel(self, narrative: list, total_sample: int) -> list:
        """
        Toma la muestra de oraciones en la novela de forma aleatoria pero lo más equitativamente posible entre capítulos.

        Args:
            narrative (list of Sent_token): Lista de oraciones de narrativa ya etiquetada y procesada.
            total_sample (int): Total de oraciones que debe contener la muestra.

        Returns:
            list of Sent_token: Oraciones muestreadas de la novela.
        """
        samples = self.distribution_sents(total_sample, narrative)
        samples = [random.sample(narrative[e], int(s)) for e, s in enumerate(samples)]
        return [s for sample in samples for s in sample]
   
    def accounts_sample(self, att: str, narrativa: list, total_sents: int) -> dict:
        """
        Conteo de ocurrencias de la muestra.


        Args:
            att (str): Atributo de la clase Token.
            narrative (list of Sent_token): Lista con las oraciones de narrativa en la novela.
            total_sents (int): Total de oraciones que debe contener la muestra.
       
        Returns:
            dict: Diccionario con el conteo de ocurrencias del atributo del token.
        """
        muestra = self.sample_novel(narrativa, total_sents)
        return dict(sorted(Counter([getattr(token, att) for sent in muestra for token in sent if not token.is_space]).items()))


    def scalability_(self, narrative: list, att: str):
        """
        Algoritmo se autosimilitud de la distribución de categorías entre una muestra y todo la novela.

        Args:
            narrative (list of Sent_token): Lista con las oraciones de narrativa en la novela.
            att (str): Atributo de la clase Token.

        Returns:
            resultado (list of dict): Lista de diccionarios con los valores de las distribuciones para la i-ésima muestra.
            x (list of float): Valores del eje x para las muestras (total de oraciones para la muestra).
            distancia_coseno (list of float): Valores del eje y de las muestras (distancia coseno de la muestra a toda la novela).
            distancia_jessen (list of float): Valores del eje y de las muestras (distancia Jensen-Shannon de la muestra a toda la novela).
        """
        resultado = []                                      # Inicialización
        distancia_coseno = []
        distancia_jessen = []
        x=[]
        num_sent = sum([len(n) for n in narrative])         # obtiene el número de oraciones en la narrativa de la novela
        # Obtiene el distribución de ocurrencias del atributo att en la novela  
        original =  self.normaliza_accounts(dict(sorted(Counter([getattr(token, att) for chap in narrative for sent in chap for token in sent if not token.is_space]).items())))
        keys = list(original.keys())
        while num_sent > 0:
            # Muestra con num_sent oraciones de la novela y encuentro su conteo de ocurrencias
            # respetando las llaves de toda la novela inicializadas en 0
            dic_sample = dict.fromkeys(keys, 0)
            sample = self.accounts_sample(att, narrative, num_sent)
            for s in sample.keys():
                dic_sample[s] = sample[s]
            dic_sample = self.normaliza_accounts(dic_sample)
            resultado.append(dic_sample)
            # Distancias de similitud de la muestra a las de toda la novela
            distancia_coseno.append(self.distance_cosine(np.array(list(original.values())), np.array(list(dic_sample.values()))))
            distancia_jessen.append(self.distance_JensenShannon(np.array(list(original.values())), np.array(list(dic_sample.values()))))            
            x.append(num_sent)
            # Disminuir en 100 el número de oraciones de la muestra
            num_sent -= 100
        x = np.array(x)
        x = x/x.max()
        # Tranformación para normalizar
        distancia_coseno = np.array(distancia_coseno)
        distancia_coseno = distancia_coseno/distancia_coseno.max()
        distancia_jessen = np.array(distancia_jessen)
        distancia_jessen = distancia_jessen/distancia_jessen.max()
        # El vector x, distancia coseno y jensen se devuelven al reves, ya que se fue decrementando las oraciones    
        return resultado, x[::-1], distancia_coseno[::-1], distancia_jessen[::-1]
   
    def test_scalability(self, root_path: str, att: str, total_repeat: int, condition: Callable)-> pd.DataFrame:
        """
        Autosimilitud de todas las novelas en la ruta de carpeta.

        Args:
            root_path (str): Ruta de la carpeta con las novelas del autor
            att (str): Atributo de Token a evaluar.
            total_repeat (int): Total de veces que se debe correr el algoritmo de autosimilitud
            condition (func): Condición de limpieza del Token.
       
        Returns:
            pd.DataFrame: Tiene como renglones las novelas y en sus columnas los resultados del algoritmo de autosimilitud.
        """
        filas = []
        for root_book in list_path_text(root_path):
            k_fit_c, B_fit_c, k_fit, B_fit, x_vect = self.mean_scalability(root_book, att, total_repeat, condition)
            filas.append({'novela': root_book.split('.')[1].replace(' ', '_').replace(',', '').replace("'", '_'), 'k cos': k_fit_c, 'betta cos': B_fit_c, 'k jens': k_fit, 'betta jens': B_fit, 'x': x_vect})
        return pd.DataFrame(filas)

    def mean_scalability(self, root_book: str, att: str, application: int, condition: Callable):
        """
        Aplica el algoritmo de autosimilitud (scalability_) de las categorías en una novela varias veces.
       
        Args:
            root_book (str): Ruta de la novela a analizar.
            att (str): Atributo de Token a evaluar.
            application (int): Número de veces que se debe correr el algoritmo de autosimilitud en una novela.
            condition (func): Condición de limpieza del Token.

        Returns:
                                    $f(x) = A * x^{C}$
            Valores para reconstruir la curva de la distancia coseno de la muestra a la novela.
            A_fit_c (np.ndarray): Valor de A.
            C_fit_c (np.ndarray): Valor de C
            Valores para reconstruir la curva de la distancia Jensen-Shannon de la muestra a la novela.
            A_fit (np.ndarray): Valor de A.
            C_fit (np.ndarray): Valor de C.
           
            matrix_x.mean(axis=0) (np.ndarray): Valor de x.        
        """
        novel = Book(root_book, condition)
        narrativa = self.separate_novel(novel_spaCy=novel, is_narrative=True)
        pila = True
        conta = 0
        filas_x = []
        filas_coseno = []
        filas_jenssen = []
        while pila:
            _, vec_x, d_cos, d_jes = self.scalability_(narrativa, att)
            filas_x.append(vec_x)
            filas_coseno.append(d_cos)
            filas_jenssen.append(d_jes)
            conta+=1
            if conta >= application:
                pila = False
        matrix_x = np.array(filas_x)
        matrix_cos = np.array(filas_coseno)
        matrix_jes = np.array(filas_jenssen)
        fig, ax = plt.subplots(1, 2, figsize=(12,5))
        A_fit_c, C_fit_c, y_aj_c = self.function_fit(matrix_x.mean(axis=0), matrix_cos.mean(axis=0))
        # Figura de las distancias coseno de la muestra al todo
        ax[0].plot(matrix_x.mean(axis=0), matrix_cos.mean(axis=0),
                   label= f'Distancia coseno (redimensionado) promedio')
        ax[0].plot(matrix_x.mean(axis=0), A_fit_c*((matrix_x.mean(axis=0))**C_fit_c), '--',
                   label = r'No lineal, $A_{0}*(x**c)$'f', \n'r'$A_{0} =$'f', {round(A_fit_c, 4)}, C = {round((C_fit_c), 4)} R² = {round(self.pearson_r( matrix_cos.mean(axis=0), y_aj_c)**2, 4)}, \n, ECM = {round(self.mean_square_error( matrix_cos.mean(axis=0), y_aj_c), 4)}, EAM = {round(self.mean_absolut_error( matrix_cos.mean(axis=0), y_aj_c), 4)}')#\nERM = {round(self.mean_relative_error( matrix_cos.mean(axis=0), y_aj),4)}')
        self.activate_grid(ax[0])
        ax[0].set_title(f'Distancia coseno de la novela {novel.name_novel}')
        ax[0].set_xlabel(f'Proporción de oraciones tomadas de la novela')
        ax[0].set_ylabel(f'Distancias coseno redimensionada')
        ax[0].legend()
        # Figura de las distancias Jensen-Shannon de la muestra al todo
        ax[1].plot(matrix_x.mean(axis=0), matrix_jes.mean(axis=0),
                   label= f'Distancia jensen (redimensionado) promedio')
        A_fit, C_fit, y_aj = self.function_fit(matrix_x.mean(axis=0), matrix_jes.mean(axis=0))
        ax[1].plot(matrix_x.mean(axis=0), A_fit*((matrix_x.mean(axis=0))**C_fit), '--',
                   label = r'No lineal, $A_{0}*(x**c)$'f', \n'r'$A_{0} =$'f', {round(A_fit, 4)}, C = {round((C_fit), 4)} R² = {round(self.pearson_r(matrix_jes.mean(axis=0), y_aj)**2, 4)}, \n, ECM = {round(self.mean_square_error(matrix_jes.mean(axis=0), y_aj), 4)}, EAM = {round(self.mean_absolut_error(matrix_jes.mean(axis=0), y_aj), 4)}')#\nERM = {round(self.mean_relative_error(matrix_jes.mean(axis=0), y_aj),4)}')
        ax[1].set_xlabel(f'Proporción de oraciones tomadas de la novela')
        ax[1].set_ylabel(f'Distancias Jensen-Shannon redimensionada')
        self.activate_grid(ax[1])
        ax[1].legend()
        plt.show()
        return A_fit_c, C_fit_c, A_fit, C_fit, matrix_x.mean(axis=0)

    def betta_k_autosimilarity(self, df: pd.DataFrame, label_k: str, label_betta: str, publish_novels: list,
                               labels: list, name_author: str, figsize: tuple = (10, 6)) -> None:
        """
        Gráfica los valores de betta y k de la ley de potencias obtenida en la autosimilitud.

        Args:
            df (pd.DataFrame): Data Frame que devuelve la función test_scalability.
            label_k (str): Etiqueta k para las gráficas de la curva $f(x) = k * x^{\\beta}$.
            label_betta (str): Etiqueta beta para las gráficas de la curva.
            publish_novels (list of int): Lista con la fecha de publicación de las novelas.
            labels (list of str): Lista con el nombre de las novelas.
            name_author (str): Nombre del autor.
            figsize (tuple, optional): Tamaño de la figura (alto, ancho).
        """
        fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=True)
        ax[0].plot(publish_novels, df[label_k], label=label_k)
        self.activate_grid(ax[0])
        ax[0].legend()
        ax[1].plot(publish_novels, df[label_betta], label=label_betta)
        ax[1].legend()
        self.activate_grid(ax[1])
        fig.suptitle(f'Parámetros k y b, en la función f(x) = '+ r'$k\,x^{\beta}$'+f'\nen la autosimilitud de las novelas de {name_author}', fontsize=14)
        _ = ax[1].set_xticks(publish_novels, labels, rotation=90)
       
    def measure_similarity_novels(self, df: pd.DataFrame, label_k: str, label_betta: str,
                                  name_author: str, distance_type: str, figsize: tuple) -> None:
        """
        Gráfica las medidas de autosimilitud entre novelas.

        Args:
            df (pd.DataFrame): Data Frame que devuelve la función test_scalability.
            label_k (str): Etiqueta k para las gráficas de la curva $f(x) = k * x^{\\beta}$.
            label_betta (str): Etiqueta beta para las gráficas de la curva.
            name_author (str): Nombre del autor.
            distance_type (str): Tipo de distancia utilizada para medir la similitud entre vectores.
            figsize (tuple): Tamaño de la figura (alto, ancho).
        """
        cmap = plt.cm.turbo
        colors = cmap(np.linspace(0, 1, len(df)))
        curvas = []
        for i in range(len(df)):
            curvas.append((df['x'][i], df[label_k][i] * (df['x'][i]**df[label_betta][i])))
            plt.figure(figsize=(figsize))
            for e,c in enumerate(curvas):
                if e!=i:
                    plt.plot(c[0], c[1], label= f"{df['novela'][e]}", color= colors[e])
                else:
                    plt.plot(c[0], c[1], '--', label= f"{df['novela'][e]}", color= colors[e],  linewidth=3.5)
            self.activate_grid(plt)
            plt.xlabel(f'Proporción de oraciones tomadas de la novela')
            plt.ylabel(f'Distancia {distance_type} redimensionada')
            plt.title(f'Autosimilitud de la distancia {distance_type} para {name_author}')
            texto = (
                r'$d(x)=k\,x^{\beta}$' '\n'
                r'$k \in [%.3f, %.3f]$' '\n'
                r'$\beta \in [%.3f, %.3f]$'
            ) % (
                df[label_k].min(),
                df[label_k].max(),
                df[label_betta].min(),
                df[label_betta].max()
            )
            plt.text(
            0.05, 0.95, texto,
            transform=plt.gca().transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
            )
            plt.legend()
            plt.show()