from Base.Process import Process
import matplotlib.pyplot as plt         # Gráficos
import numpy as np                      # Manejo eficaz de arreglos
import spacy                            # Procesamiento del lenguaje natural
import pandas as pd
from Base.AuthorCollection import AuthorCollection


class Distribution(Process):
    def __init__(self) -> None:
        """
        Hereda los métodos y atributos de la clase Process.

        Attributes:
            datemin (int): Fecha de la primer novela de IM.
            datemax (int): Fecha de la última novela de PDJ.
        """
        super().__init__()
        # Ventana temporal
        self.datemin = 1954  
        self.datemax = 2012  

    def frame_distributions(self, books_spaCy: AuthorCollection, att: str, is_narrative: bool=True):
        """
        Devuelve las distribuciones de las novelas en un dataframe.

        Args:
            book_spaCy (AuthorCollection): Novelas del autora procesadas.
            att (str): Atributo de Token a evaluar.
            is_narrative (bool, optional): True para evaluar las oraciones de narrative, False para las de diálogo.
            Predeterminado True.
       
        Returns:
            pd.DataFrame : Data Frame con las distribuciones del atributo seleccionado en las novelas.
        """
        df = self.distributionOnTime(books_spaCy, att, is_narrative)
        df = pd.DataFrame(df)
        df.index = [x for x in books_spaCy.mynovels]
        return df

    def distributionOnTime(self, books_spaCy: AuthorCollection, att: str, is_narrative: bool= True):
        """
        Distribuciones en el tiempo del atributo seleccionado para evaluar.

        Args:
            book_spaCy (AuthorCollection): Novelas del autora procesadas.
            attr (str): Atributo de Token a evaluar.
            is_narrative (bool): True para evaluar las oraciones de narrative, False para las de diálogo.
            Predeterminado True.
       
        Returns:
            list of dict: Lista de diccionarios, cada diccionario contiene la distribución del atributo en su respectiva novela.
        """
        # Conteo de ocurrencias del atributo (att) en las novelas
        OriDistribution = [self.accounts_book(novel_spaCy = getattr(books_spaCy, novel), att=att, is_narrative= is_narrative)   for novel in books_spaCy.mynovels]
        u = sorted(set().union(*OriDistribution))           # Llaves utilizadas en todas las novelas
        # Corrige los valores de las distribuciones para que todas tengan la misma dimensión
        # y las mismas columnas ordenadas de igual manera.
        ObjDistr = []
        for dist in OriDistribution:
            # Actualiza las llaves y sus valores, colocando un 0 si la llave no aparece en la novela o su valor previo obtenido si existe
            dic = {k: dist.get(k, 0) for k in u}
            dic = dict(sorted(dic.items()))
            ObjDistr.append(self.normaliza_accounts(dic))
        return ObjDistr
       
    def labels_on_the_time(self, att: str, books_spaCy: AuthorCollection, label_find: str):
        """
        Capturar una categoría en el tiempo.

        Args:
            att (str): Atributo de Token a evaluar.
            books_spaCy (AuthorCollection): Novelas del autora procesadas.
            label_find (str): etiqueta que se quiere capturar.

        Returns:
            dict: Diccionario de una categoría en el tiempo.
        """
        label_ = dict()    
        dstb = self.distributionOnTime(books_spaCy= books_spaCy, att= att, is_narrative=True)
        for e, novel in enumerate(books_spaCy.mynovels):    
            try:
                label_[novel] = dstb[e][label_find]     # Recupera el valor de la etiqueta en la e-ésima novela.
            except KeyError:                            # sí la etiqueta no existe en la novela
                label_[novel] = 0
        return label_


    def beteween_grammar(self, find_cat: list, att: str, books_spaCy: AuthorCollection, is_Murdoch: bool= True, ax= plt, fontsize: int= 20, linewidth: float= 3.5):
        """
        Despliega la probabilidad de ocurrencia de una lista de etiquetas en las diferentes novelas del autor.

        Args:
            find_cat (list of str): Etiquetas para observar en el tiempo.
            att (str): Atributo de Token, las etiquetas deben existir en el atributo.
            books_spaCy (AuthorCollection): Novelas del autor ya procesadas.
            is_Murdoch (bool, optional): True si la autora es IM, False si es PDJ, predeterminado True.
            ax (plt or axes): Figura donde se mostrará el comportamiento de las etiquetas.
            fontsize (int): Tamaño de título y ejes en la figura.
            linewidth (float): Grosor de las líneas que corresponden al comportamiento de las etiquetas en el tiempo.
        """
        publish_novels = [int(x) for x in books_spaCy.publish_n]
        for f in find_cat:
            # Probabilidad en las etiquetas en las diferentes novelas, dibujadas en la misma gráfica.
            one_label = self.labels_on_the_time(att =att, label_find = f, books_spaCy=books_spaCy)
            ax.plot(publish_novels, [y for y in one_label.values()], label=f, marker='x', linewidth=linewidth)
        ages = np.array(publish_novels) - books_spaCy.birth             # Edad del autor para la fecha de publicación de cada novela
       
        if ax == plt:
            # Etiquetas del eje X (novelas), título y títulos de ejes de una figura plt.
            _ = ax.xticks(publish_novels, [x for x in books_spaCy.mynovels], rotation=90)
            ax.title(f'Categorías de {"Murdoch" if is_Murdoch else "James"} a lo largo de su trayectoria', fontsize=fontsize+5)
            ax.xlabel(f'Novelas', fontsize=fontsize)
            ax.ylabel(f'Proporción de las categorías en la novela', fontsize=fontsize)
            ax.xlim(self.datemin-1, self.datemax+1)   # Ventana temporal.
        else:
            # Etiquetas del eje X. título y título de ejes de una figura axes.
            _ = ax.set_xticks(publish_novels, [x for x in books_spaCy.mynovels], rotation=90)
            ax.set_title(f'Categorías de {"Murdoch" if is_Murdoch else "James"} a lo largo de su trayectoria', fontsize=fontsize+5)
            ax.set_xlabel(f'Novelas', fontsize=fontsize)
            ax.set_ylabel(f'Proporción de las categorías en la novela', fontsize=fontsize)
            ax.set_xlim(self.datemin-1, self.datemax+1)
        self.activate_grid(ax)
        #   Leyenda
        ax.tick_params(axis='both', labelsize=fontsize-5)
        ax.legend(loc='upper center', ncol= len(find_cat)/2, fontsize=fontsize-5)
   
    def show_labels_one_by_one(self, list_labels: list, att: str, books_spaCy: AuthorCollection, label_per_row: int=5, is_Murdoch: bool= True, figsize: tuple=(50,50)):
        """
        Muestra es una rejilla de figuras el comportamiento en el tiempo de las etiquetas solicitada, cada etiqueta se
        muestra de forma individual.

        Args:
            list_labels (list of str): lista de las etiquetas que se mostraran en la rejilla.
            att (str): Atributo de Token, las etiquetas deben estar en el atributo.
            books_spaCy (AuthorCollection): Novelas de la autora ya procesadas.
            label_per_row (int, optional): Total de columnas en la rejilla de figuras, predeterminado 5.
            is_Murdoch (bool, optional): True si la autora es IM, False si es PDJ, predeterminado True.
            figsize (tuple, optional): Tupla con el ancho y alto de la rejilla de figuras.
        """
        idx_label = 0                                                                   # Índice de las etiquetas en 0
        n_total = len(list_labels)                                                      # Total de etiquetas que deben mostrar
        n_row = n_total // label_per_row + (1 if n_total % label_per_row != 0 else 0)   # Total de renglones en la rejilla de figuras
        fig, axs = plt.subplots(ncols=label_per_row, nrows=n_row, figsize=figsize)
        for row in range(n_row):
            for col in range(label_per_row):
                if idx_label <n_total:                    
                    find = list_labels[idx_label]                                       # Etiqueta con el i-ésimo índice
                    # Comportamiento a lo largo de las diferentes novelas de la i-ésima etiqueta en la i-ésima figura.
                    test = self.labels_on_the_time(att = att, label_find = find, books_spaCy=books_spaCy)
                    x = [i for i in books_spaCy.publish_n]
                    y = [v for v in test.values()]
                    axs[row, col].plot(x, y, label=f'{find}', color = 'g')            
                    axs[row, col].set_title(f'{find} :  {spacy.explain(find)}', fontsize=12)
                    axs[row, col].set_xlim(self.datemin-1, self.datemax+1)
                    self.activate_grid(axs[row, col])
                    idx_label += 1                                                      # Recorriendo todas las etiquetas
                else: # Las figuras en blanco las ponemos en la misma ventana de tiempo.
                    axs[row, col].set_xlim(self.datemin-1, self.datemax+1)
                if row == n_row -1:                                                     # último renglón de las figuras con etiquetas en el eje x.
                        axs[row, col].set_xticks(x, [k+1 for k in range(len(books_spaCy.mynovels))], rotation=90)
        # Título de gráficos dependiendo si el autor fue I. Murdoch o no
        fig.suptitle(f'Distribución en el tiempo de las etiquetas tipo {att}\npara el autor {"Iris Murdoch" if is_Murdoch else "P.D. James"}', fontsize=20)