from Base.Process import Process
from Base.Book import Book
from Base.metodos_utiles import list_path_text
import numpy as np                      # Manejo eficaz de arreglos
from collections import Counter         # Conteo de ocurrencias
import matplotlib.pyplot as plt         # Gráficos
import matplotlib.cm as cm              # Mapas de color
import pandas as pd                     # Uso de dataframes
from collections.abc import Callable

class Stylometrics(Process):
    def __init__(self):
        """
        Hereda los métodos y atributos de la clase Process.

        Attributes:
            columns (list of str): Nombre de las columnas para el dataFrame con sus respectivos resultados.
        """
        super().__init__()
        self.columns = ['Novela', 'Publicado', 'Edad', 'total vocabulario', 'total lemmas', 'total de palabras',
                        'tamaño promedio de palabras', 'porcentaje de oraciones de narrativa', 'total de oraciones',
                        'tamaño promedio de oración', 'MDD', 'proporcion stopwords', 'stopword promedio por oración']

    def set_attribute(self, text_plane: list, att: str, condition: Callable) -> list:
        """
        Recorre cada token el la lista texplane, convierte al token en su atributo correspondiente y hace un
        conjunto de esto para tener valores únicos ordenados.

        Args:
            text_plane (list of Token): Lista de Tokens.
            att (str): Atributo de Token a evaluar.

        Returns:
            list: lista ordenada de atributos de Token únicos
        """
        return sorted(set([getattr(t, att) for t in text_plane if condition(t)]))
   
    def stylometrics_measurements(self, root_book: str, author: str, columns: list,
                                  birth: int, condition: Callable) -> dict:
        """
        Medidas estilométricas de una novela.

        Args:
            root_book (str): Ruta del texto que se va a analizar.
            author (str): Nombre del autor que se analiza.
            columns (list of str): Nombre de las columnas para el dataFrame con sus respectivos resultados
            birth (int): Fecha de nacimiento del autor.
            condition (func): Condición de limpieza del Token.

        Returns:
            dict: Diccionario con los resultados
        """
        novel_dict = dict.fromkeys(columns, None)                               # Dataframe con los datos que se van a calcular
        novel = Book(root_book, condition)
        setattr(novel, 'author', author)                                        # Se añade como atributo el nombre del autor
        novel_dict['Novela'] = novel.name_novel
        novel_dict['Publicado'] = int(root_book.split('.')[-2])        
        novel_dict['Edad'] = novel_dict['Publicado']- birth
        narrativa = self.separate_novel(novel_spaCy=novel, is_narrative=True)   # Narrativa de la novela
        dialogo = self.separate_novel(novel_spaCy=novel, is_narrative=False)
        num_sent_dia = sum([len(d) for d in dialogo])
        sent_text = [[t for t in sent if condition(t)] for chap in narrativa for sent in chap if len(sent)!=0]
        num_sent_nar = len(sent_text)                                           # Total de oraciones en la narrativa
        text_plane = sum(sent_text, [])
        num_pal_nar = len(text_plane)                                           # Total de palabras en la narrativa
        novel_dict['porcentaje de oraciones de narrativa'] = round(num_sent_nar/(num_sent_nar+num_sent_dia), 4)
        novel_dict['tamaño promedio de oración'] = round(np.array([len([t for t in s if condition(t)]) for c in narrativa for s in c]).mean(), 4)
        novel_dict['total de oraciones'] = num_sent_nar
        novel_dict['total de palabras'] = num_pal_nar
        novel_dict['total vocabulario'] = round(len(self.set_attribute(text_plane, 'text', condition)), 4)
        novel_dict['total lemmas'] = round(len(self.set_attribute(text_plane, 'lemma_', condition)), 4)
        novel_dict['tamaño promedio de palabras'] = round(np.array([len(t) for c in narrativa for s in c for t in s if condition(t)]).mean(), 4)
        dd = [getattr(t, 'dd') for t in text_plane if condition(t)]            
        novel_dict['MDD'] = round(sum(dd)/(len(dd)-num_sent_nar), 4)            # Distancia de dependencia promedio
        tot_stopword = [t for t in text_plane if t.is_stop]
        novel_dict['proporcion stopwords'] = round(len(tot_stopword) / num_pal_nar, 4)
        novel_dict['stopword promedio por oración'] = round(np.array([len([t for t in sent if t.is_stop]) /len(sent) for sent in sent_text]).mean(), 4)
        return novel_dict
       
    def lexical_syntactic(self, root_path: str, author: str, birth: int, condition: Callable) -> pd.DataFrame:
        """
        Medidas léxicas y sintácticas de todas las novelas de un autor.

        Args:
            root_path (str): Ruta de la carpeta con todas las novelas de un autor.
            author (str): Nombre del autor que se analiza.
            birth (int): Fecha de nacimiento del autor.
            condition (func): Condición de limpieza del Token.
   
        Returns:
            pd.DataFrame: Medidas estilométricas de todas las novelas de un autor.
        """
        paths = list_path_text(root_path)
        novel_lex = []
        for root_novel in paths:
            novel_lex.append(self.stylometrics_measurements(root_novel, author, self.columns, birth, condition))
        return pd.DataFrame(novel_lex)  

    def behaivor_novel(self, root_book: str, author: str, condition: Callable, samples: int= 10,
                       att: str= 'pos_', categories: list = ['NOUN', 'VERB'], removes_cat: list = []) -> None:  
        """
        Gráfica el comportamiento de las categorías en la lista en el desarrollo de una novela.

        Args:
            root_book (str): Ruta del texto que se va a analizar.
            author (str): Nombre del autor que se analiza.
            condition (func): Condición de limpieza del Token.
            samples (int, optional): Número de veces que se parte la novela, predeterminado 10
            att (str): Atributo de Token a evaluar.
            categories (list of str, optional): Lista con las categorías que se desea modelar, predeterminado sujeto y verbo
            removes_cat (list of str): Lista con las categorías que no desea mostrar, predeterminado mostrar todas.
        """  
        novel = Book(root_book, condition)
        setattr(novel, 'author', author)
        narrativa = self.separate_novel(novel_spaCy=novel, is_narrative=True)
        #total de oraciones en la narrativa
        num_sent_nar = sum([len(x) for x in narrativa])
       
        sent_narr = [sent for chap in narrativa for sent in chap]
       
        #Total de oraciones en cada muestra
        entero = num_sent_nar//samples
        ult = entero + (num_sent_nar % samples)
        print(f'Cada muestra tienen un total de {entero} oraciones, excepto la última que tiene {ult}')

        #Encontramos las distribuciones por cada muestra en diccionarios que tienen como llave la lista de categorias (text, lemma_, pos_, tag_)
        # y como valor el conteo de estas en la muestra
        accounts = []
        for c in range(samples):
            idx_min = c*entero
            idx_max = (c+1)*entero
            if c == samples-1:
                idx_max = num_sent_nar
            #inicializamos la lista que contendrá los tokens de la muestra actual
            tokens_actuales = []
            for i in range(idx_min, idx_max):
                #tomamos el atributo de cada token ignorando los espacios en blanco
                sent_actual = [getattr(x, att) for x in sent_narr[i] if condition(x)]
                #Agregamos todos los tokens de todas las oraciones a nuestra lista de tokens actual
                tokens_actuales+= sent_actual
            #Hacemos el conteo de los tokens de cada muestra
            accounts.append(dict(sorted(Counter(tokens_actuales).items())))
        #Encontramos todas las llaves utilizadas
        u = sorted(set().union(*accounts))
        #Corregimos los valores de las distribuciones para que todas tengan la misma dimensión y la misma columna para poder comparar
        distr = []

        for dist in accounts:
            #Los valores que ya tenemos los actualizamos y las llaves que no tiene esta novela pero que estan en otra obra se pone en 0
            dic = {k: dist.get(k, 0) for k in u}
            distr.append(self.normaliza_accounts(dic))
     
        for m in  [c for c in categories if c not in removes_cat]:
            val = m
            x = [i for i in range(len(distr))]
            y = []
            for d in distr:
                y.append(d[val])
            plt.plot(x, y, label =f'{val}')
           
        plt.title(f'Categorías de {novel.author} en la\nnovela {novel.name_novel}')
        plt.xlabel(f'Porción de oraciones tomadas')
        plt.ylabel(f'Proporción de las categorías en la novela')
        plt.xticks([i for i in range(len(distr))], [(i*entero, (i+1)*entero) if i!= len(distr)-1 else (i*entero, num_sent_nar) for i in range(len(distr))], rotation=90)
        self.activate_grid(plt)
        plt.legend()
        plt.show()    
   
    def leyHeaps(self, novel_spaCy: Book, att: str, condition: Callable):  
        """
        Ley de Heaps en una novela.
       
        Args:
            novel_spaCy (Book): Libro ya procesado por spaCy.
            att (str): Atributo de Token a evaluar.
            condition (str): Condición de limpieza del Token.

        Returns:
            x (np.ndarray): vector x.
            y (np.ndarray): vector y (valores reales).
            k_fit (np.float): valor para k. $f(x) = k * x^{\\beta}$
            B_fit (np.float): valor para beta.
        """  
        narrativa = self.separate_novel(novel_spaCy=novel_spaCy, is_narrative=True)
        tokens = [token for chap in narrativa for sent in chap for token in sent if condition(token)] # and not token.is_stop]
        vocabulario = set()
        vector = []
        for e, t in enumerate(tokens):
            vocabulario.add(str(getattr(t, att)))
            vector.append((e+1, len(vocabulario)))
        x = np.array([x for x, y in vector])
        y = np.array([y for x, y in vector])
        k_fit, B_fit, y_aj = self.function_fit(x, y)
        return x, y, k_fit, B_fit

    def vocabulary_vs_token(self, root_path: str, birth: int, author: str,
                            att: str, condition: Callable) -> pd.DataFrame:
        """
        Ley de Heaps aplicado a todas las novelas de un autor.

        Args:
            root_path (str): Ruta de la carpeta con todas las novelas de un autor.
            birth (int): Fecha de nacimiento del autor.
            author (str): Nombre del autor que se analiza.
            att (str): Atributo de Token a evaluar.
            condition (func): Condición de limpieza del Token.

        Returns:
            pd.DataFrame: Resultados con sus respectivos valores para cada novela.
        """
        K_t = []
        B_t = []
        function_V = []
        novelas = [n.split('.')[-3] for n in list_path_text(root_path)]
        publisn_novels = [int(n.split('.')[2]) for n in list_path_text(root_path)]
        vect_=[]

        for path in list_path_text(root_path):
            novel = Book(path, condition)
            #novelas.append(novel.name_novel)
            x, y, k_fit, B_fit = self.leyHeaps(novel, att, condition)
            vect_.append((x, y))
            K_t.append(k_fit)
            B_t.append(B_fit)
            function_V.append(k_fit*(x**(B_fit)))
       
        cmap = cm.turbo  # puedes cambiar el colormap
        colors = cmap(np.linspace(0, 1, len(function_V)))
        #fig, ax = plt.subplots(2, 1, figsize=(15, 30), sharex=True)
        curvas = []
        for e, ((x,y), z) in enumerate(zip(vect_, function_V)):
            curvas.append((x, y, z))
            fig, ax = plt.subplots(1, 1, figsize=(8, 9), sharex=True)
            for i, (cx, cy, cz) in enumerate(curvas):
                if e != i:
                #    ax[0].plot(cx, cy, label = f'{novelas[i]}--{publisn_novels[i]}', color=colors[i])
                    plt.plot(cx, cz, label = f'{novelas[i]}--{publisn_novels[i]}', color=colors[i])
                else:
                #    ax[0].plot(cx, cy, '--', linewidth=3.5, label = f'{novelas[i]}--{publisn_novels[i]}', color=colors[i])
                    plt.plot(cx, cz, '--', linewidth=3.5, label = f'{novelas[i]}--{publisn_novels[i]}', color=colors[i])
        #    fig.supxlabel('Total de tokens')
            plt.xlabel('Total de tokens')
        #    fig.supylabel('Tamaño de vocabulario')
            plt.ylabel('Tamaño de vocabulario')
        #    ax[0].set_title(f'Vocabulario vs Tokens (Original) para la autora {author}')    
            plt.title(f'Modelo matemático de aproximación \nf(x) = k * (x**β) para la autora {author}')
        #    Stil.activate_grid(ax[0])
        #    ax[0].legend()
            self.activate_grid(plt)
            plt.legend()
        plt.show()
       
        fig, ax = plt.subplots(2, 1, figsize=(7,7), sharex=True)
        ax[0].plot(np.array(publisn_novels)-birth, K_t, label=f'Comportamiento de k en las distintas novelas')
        self.activate_grid(ax[0])
        ax[0].set_title(f'Modelo matemático de aproximación f(x) = k * (x**β)')
        ax[0].legend()
        #plt.show()
        ax[1].plot(np.array(publisn_novels)-birth, B_t, label = f'Comportamiento de β en las distintas novelas')
        self.activate_grid(ax[1])
        ax[1].set_xticks(np.array(publisn_novels)-birth,np.array(novelas), rotation=90)
        ax[1].legend()
        return pd.DataFrame({'novelas': novelas,'k voca': K_t, 'betta voca': B_t, 'func V': function_V})
