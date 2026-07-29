from operator import itemgetter         # Recuperar atributos de objetos
from collections import Counter         # Conteo de ocurrencias
import numpy as np                      # Manejo eficaz de arreglos
import matplotlib.pyplot as plt         # Gráficos
from scipy.optimize import curve_fit    # Importamos el modulo scipy.optimize para hacer una regresión no lineal
from Base.Chapter import Chapter
from Base.Book import Book

class Process():
    def __init__(self):
        """
        Lista de verbos del habla
        """
        self.verbs_dicendi = ['accuse', 'admit', 'advise', 'affirm', 'agree', 'agree', 'answer', 'answer', 'apologize',
                              'argue', 'ask', 'assure', 'assure', 'bark', 'beg', 'bellow', 'blame', 'breathe', 'call out',
                              'challenge', 'chuckle', 'comment', 'complain', 'compliment', 'concede', 'confess', 'confide',
                              'confirm', 'congratulate', 'console', 'contradict', 'convince', 'demand', 'deny', 'deny', 'describe',
                              'discourage', 'dispute', 'dissuade', 'encourage', 'entreat', 'exclaim', 'exclaim', 'explain', 'gasp',
                              'giggle', 'greet', 'growl', 'guarantee', 'hiss', 'implore', 'inquire', 'insist', 'insult', 'introduce',
                              'invite', 'lament', 'mention', 'mumble', 'murmur', 'mutter', 'object', 'offer', 'order', 'persuade',
                              'plead', 'praise', 'propose', 'rant', 'recommend', 'refuse', 'remark', 'remind', 'reply', 'request',
                              'respond', 'retort', 'roar', 'say', 'scoff', 'scold', 'scream', 'shout', 'sigh', 'snap', 'snarl',
                              'snicker', 'spat', 'splutter', 'sputter', 'state', 'suggest', 'taunt', 'tease', 'tell', 'vow', 'warn',
                              'whine', 'whisper', 'yell']

    def separate_text(self, chapter_spaCy: Chapter, is_narrative: bool = True) -> list:
        """
        Obtiene los índices de las oraciones de narrativa ó del diálogo de un capítulo.

        Args:
            chapter_spaCy (Chapter): Capítulo de la novela ya preprocesado.
            is_narrative (bool, optional): predeterminado True sí lo que se buscan son los índices de 
            la narrativa. False sí se desea buscar los índices de las oraciones del diálogo.
       
        Returns:
            list of int: Lista con los índices del diálogo o la narrativa.
        """
        idx_narrative = []
        idx_dialogue = []
        for e, sent in enumerate(chapter_spaCy):
            #Si el primer token de la oración es un signo de puntuación o el verbo raíz de la oración esta en la lista de verb dicendi se cataloga como diálogo,
            if sent[0].is_punct and sent[0].is_sent_start:
                idx_dialogue.append(e)
            elif sent.root.lemma_.lower() in self.verbs_dicendi:
                idx_dialogue.append(e)
            # en caso contrario como narrativa
            else:
                idx_narrative.append(e)
        return idx_narrative if is_narrative else idx_dialogue

    def separate_novel(self, novel_spaCy: Book, is_narrative: bool) -> list:
        """
        Obtiene las oraciones de narrativa ó diálogo en todos los capítulos de la novela.

        Args:
            novel_spaCy (Book): Novela ya preprocesada
            is_narrative (bool, optional): predeterminado True sí lo que se buscan son los índices de 
            la narrativa. False sí se desea buscar los índices de las oraciones del diálogo.
       
        Returns:
            list of Sent_Token: Oraciones de narrativo o diálogo en la novela.
        """
        text = []
        for chap in novel_spaCy.chapters:
            idx_c = self.separate_text(chap.sents, is_narrative)
            #recupera la narrativa (o diálogo) con los índices de las oraciones
            text.append(list(map(chap.sents.__getitem__, idx_c)))
        return text

    def accounts_chapt(self, chapter_spaCy: Chapter, att: str) -> dict:
        """
        Cambia los tokens de las oraciones en el capítulo por su atributo correspondiente, 
        hace el conteo de ocurrencia con Counter y los ordena.

        Args:
            chapter_spaCy (Chapter): Capítulo de la novela ya preprocesado.
            att: Atributo del Token a evaluar.
       
        Returns:
            dict: Conteo de ocurrencias de los tokens usando el atributo att en el capítulo.  
        """
        return dict(sorted(Counter([getattr(t, att) for sent in chapter_spaCy for t in sent if not t.is_space]).items()))


    def accounts_book(self, novel_spaCy: Book, att: str, is_narrative: bool = True) -> dict:
        """
        Conteo de ocurrencias en la novela.

        Args:
            novel_spaCy (Book): Novela ya preprocesada.
            att (str): Atributo del Token a evaluar.
            is_narrative (bool, optional): predeterminado True sí lo que se buscan son los índices de 
            la narrativa. False sí se desea buscar los índices de las oraciones del diálogo.
           
        Returns:
            dict: Diccionario con el conteo de ocurrencias de toda la novela.
        """
        dic_acc = dict()
        acc_chapts = []
        # Recorre cada capítulo y encuentra su conteo de ocurrencia
        for chap in novel_spaCy.chapters:            
            idx_aux = self.separate_text(chap, is_narrative)
            if idx_aux != []:
                docs = list(itemgetter(*idx_aux)(chap))                 # Obtiene la narrativa (ó diálogo) a traves de sus índices
                acc_chapts.append(self.accounts_chapt(docs, att))
            else:
                print(f'No hay {"narrativa" if is_narrative else "diálogo"} en el capítulo {chap} de la novela {novel_spaCy.name_novel}')
                acc_chapts.append([])
        # Unifica el conteo de ocurrencias de cada capítulo en un diccionario de ocurrencias de toda la novela.
        for acc in acc_chapts:
            for k in acc.keys():
                if k not in dic_acc:
                    dic_acc[k] = 0
                dic_acc[k] += acc[k]
        return dict(sorted(dic_acc.items()))

    def normaliza_accounts(self, dic_acc: dict) -> dict:
        """
        Normaliza el diccionario de conteo de ocurrencias.

        Args:
            dic_acc (dict): Diccionario con el conteo de ocurrencias de algún atributo de Token en la novela.

        Returns:
            dict: Diccionario de ocurrencias normalizado (Term Frequency TF).
        """
        keys = list(dic_acc.keys())
        val = np.array(list(dic_acc.values()))
        return dict(zip(keys, val/val.sum()))
   
    def distribution_plot(self, x, y, Title: str = None, x_label: str = None, y_label: str = None,
                          color: str ='green', alpha:float=1, leg_on: str='on', max_top: int = 10, max_label: int = 18) -> None:
        """
        Gráfica las distribuciones en forma de histograma, pone el eje y en escala logarítmica para apreciar 
        mejor todas las distribuciones. Adapta la figura para que se vean correctamente las etiquetas 
        del eje x, mostrando una cantidad limitada de etiquetas sí estas son demasiadas ofreciendo al usuario 
        indicar la cantidad de etiquetas, así como la cantidad de datos en la leyenda de la gráfica, los datos 
        en la leyenda son los valores máximos en forma decreciente para tener la perspectiva de las distribuciones 
        con mayor impacto.

        Args:
            x : valores del vector x
            y : valores del vector f(x)
            Title (str): Título del gráfico.
            x_label (str): Título del eje x.
            y_label (str): Título del eje y.
            color (str): color en el gráfico de barras, formato permitido de colores para matplotlib.pyplot
            alpha (float): alpha en el gráfico de barras, formato permitido de colores para matplotlib.pyplot
            leg_on (str): on para encendido de leyenda, off para no agregar leyenda.
            max_top (int): máximo número de datos que aparecerán en la leyenda
            max_label (int): máximo número de etiquetas que se mostrarán en el gráfico.
        """
        # Índices de las etiquetas que se mostrarán si es que hay más etiquetas que el máximo  a mostrar (max_label)    
        if len(x) > max_label:
            # Muestra cada step pasos en todos los índices posibles que hay
            step = int(len(x)/max_label)
            indices_to_show = list(range(0, len(x), step))
        #Si hay menos etiquetas que el número máximo a mostrar entonces se muestran todas las etiquetas.
        else:
            indices_to_show = list(range(len(x)))
        labels_to_show = [x[i] for i in indices_to_show]            # Etiquetas a mostrar usando sus índices
        plt.bar(x, y, color=color, alpha=alpha)                     # Gráfico de barras
        plt.xticks(indices_to_show, labels_to_show, rotation=90)    # Etiquetas del eje x
        plt.yscale('log')                                           # Escala logarítmica en el eje
        # Índices de las max_top etiquetas con mayor distribución
        top_indices = np.argsort(y)[-max_top:][::-1]
        handles = []
        #encontramos cuales son estas etiquetas y sus valores
        top_labels = [x[i] for i in top_indices]
        top_values = [y[i] for i in top_indices]
        #Hacemos un recuadro para mostrar estas max_top etiquetas
        for label, value in zip(top_labels, top_values):
            handle = plt.Line2D([], [], marker='s', linestyle='None',
                                markersize=10, label=f'{label} : {round(value,6)}')
            handles.append(handle)
        #Agregamos título, y el nombre de los ejes
        plt.title(Title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        #Por defecto se muestra esta tabla de las max_top etiquetas
        if leg_on == 'on':
            plt.legend(handles=handles, title=f'Top {max_top}', loc='center left',  bbox_to_anchor=(1.0, 0.5))
   
    def pearson_r(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Calcula el coeficiente de correlación lineal de Pearson.

        Args:
            x (np.array): vector x.
            y (np.array): vector f(x).
       
        Returns:
            np.float : Coeficiente de correlación de Pearson, calculado cómo:
            \frac{ \sum{ (x_i - \bar{x}) (y_i - \bar{y}) } }{ \sqrt{ \sum{ (x_i - \bar{x})^{2}} \sum{ (y_i - \bar{y})^{2} } } }.
        """
        x_b = x.mean()
        y_b = y.mean()
        return sum((x-x_b)*(y-y_b)) / np.sqrt(sum((x - x_b) **2) * sum((y - y_b) **2))


    def mean_absolut_error(self, y: np.ndarray, y_fit: np.ndarray) -> float:
        """
        Calcula el error absoluto medio (EAM).

        Args:
            y (np.ndarray): vector real f(x), donde no se sabe quién es f
            y_fit (np.ndarray): aproximación de f(x), se propone una f
       
        Returns:
            float: EAM, calculado cómo:
            \frac{1}{n} \sum{ |y - \tilde{y}| }
        """
        return (1/len(y))*sum(abs(y - y_fit))
   
    def mean_square_error(self, y: np.array, y_fit: np.array) -> float:
        """
        Calcula el error cuadrático medio (ECM).

        Args:
            y (np.ndarray): vector real f(x), donde no se sabe quién es f
            y_fit (np.ndarray): aproximación de f(x), se propone una f
       
        Returns:
            float: ECM, calculado cómo:
            \frac{1}{n} \sum{ ( y - \tilde{y} )^2 }
        """
        return (1/len(y))*sum((y - y_fit)**2)


    def mean_relative_error(self, y: np.array, y_fit: np.array) -> float:
        """
        Calcula el error relativo medio (ERM).

        Args:
            y (np.ndarray): vector real f(x), donde no se sabe quién es f
            y_fit (np.ndarray): aproximación de f(x), se propone una f
       
        Returns:
            float: ERM, calculado cómo:
            \frac{1}{n} \sum{ | \frac{ y - \tilde{y} }{y} | }, \forall y \neq 0.    
        """
        return np.mean(np.abs(y - y_fit) / y)


    #Función de para aproximación, is is_expo == True, la función es de tipo exponencial, de lo contrario es una ley de potencias
    def function_fit(self, x: np.ndarray, y: np.ndarray, a0: float = 1, c0: float=-1, is_expo: bool = False):
        """
        Funciones de ajuste
        """
        def func(x, A, k, C):
            """
            Función exponencial.

            Args:
                x (np.ndarray): Valores reales del vector f(x)
                A (float): Valor inicial de A.
                k (float): Valor inicial de k, 1/k es la cte. de decaimiento.
                C (float): Valor inicial de C.

            Returns:
                float: Valor de la exponencial de la forma:
                A e^{-(k(x-1))} + C
            """
            return A * np.exp(-(k * (x-1))) + C     # Exponencial
       
        def func2(x, k, B):
            """
            Función ley de potencia.

            Args:
                x (np.ndarray): Valores reales del vector f(x)  
                k (float): Valor inicial de k.
                B (float): Valor inicial de B.
           
            Returns:
                float: Valor de la ley de potencia de la forma:
                k * x^{B}
            """          
            return k*(x**B)                         # Ley de potencias
        """
        Hace una aproximación a los datos mediante una función propuesta usando curve_fit.

        Args:
            x (np.ndarray): Valores del vector x.
            y (np.ndarray): Valores reales del vector f(x).
            a0 (float): Condición inicial a.
            c0 (float): Condición inicial c.
            is_expo (bool, optional): Predeterminado False para hacer aproximación mediante ley de potencias, True para
            hacerlo mediante exponencial.
       
        Returns:
            if is_expo == True:
                A_fit (float): Valor de aproximado de A.
                k_fit (float): Valor de aproximado de k.
                C_fit (float): Valor de aproximado de C.
                y_fit (float): Valor de aproximado de la función f(x), usando función exponencial.
            else:
                A_fit (float): Valor de aproximado de A.
                C_fit (float): Valor de aproximado de C.
                y_fit (float): Valor de aproximado de la función f(x), usando función ley de potencia.
        """
        if is_expo:            
            p0 = [max(y), 0.1, min(y)]              # Valores iniciales
            popt, _ = curve_fit(func, x, y, p0)     # Ajuste para función exponencial
            A_fit, k_fit, C_fit = popt    
            y_fit = A_fit*np.exp(-k_fit*(x-1)) +  C_fit
            return A_fit, k_fit, C_fit, y_fit
        else:
            p02 = [a0, c0]              
            popt2, _ = curve_fit(func2, x, y, p02)  # Ajuste para ley de potencias
            A_fit, C_fit = popt2            
            y_fit = A_fit * (x**C_fit)
            return A_fit, C_fit, y_fit
     
    def activate_grid(self, a) -> None:
        """
        Activa las rejillas mayores y menores de la figura a.

        Args:
            a (plt or axes): figura para añadir rejillas.
        """
        a.minorticks_on()                                                       # Activar rejillas.      
        a.grid(which="major", color="black", linestyle="-", linewidth=0.8)      # Cuadrícula principal.
        a.grid(which="minor", color="red", linestyle="--", linewidth=0.5)       # Cuadrícula secundaria.