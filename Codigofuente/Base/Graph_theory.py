from Base.Process import Process
from Base.Similarity import Similarity
from Base.Book import Book
from Base.Sent_token import Sent_token
from collections.abc import Callable  
from Base.metodos_utiles import list_path_text
import networkx as nx                   # Manejo de grafos
import hypernetx as hnx                 # Manejo de hipergrafos
import seaborn as sns                   # Manejo de gráficos
import matplotlib.pyplot as plt         # Gráficos
import numpy as np                      # Manejo eficaz de arreglos
import pandas as pd                     # Uso de dataframes
import matplotlib.cm as cm              # mapas de color
from collections import Counter         # Conteo de ocurrencias
import copy                             # para no pasar lista por referencias

class Graph_theory(Similarity):
    def __init__(self):
        """
        Hereda los métodos y atributos de la clase Process y Similarity.
        """
        super().__init__()
   
    def n_gram_4_sent(self, sent: Sent_token, n_gramm: int, att: str='text') -> list:
        """
        Devuelve los n-gramas de una oración.

        Args:
            sent (Sent_token): Lista de tokens con la oración.
            n_gram (int): Total de gramas (tokens) en cada tupla (n-grama).
            att (str, optional): Atributo del Token a evaluar, predeterminado text.

        Returns:
            list of tuple: Lista con todos los n gramas de la oración.
        """  
        return [tuple(getattr(sent[i+j], att) for j in range(n_gramm)) for i in range(len(sent) - n_gramm + 1)]
       
    def grammas_account(self, sentences: list, n_gramm: int, att: str, condition: Callable)-> dict:  
        """
        Devuelve el conteo de ocurrencias de los n-gramas en varias oraciones.

        Args:
            sentences (list of Sent_token): Lista de oraciones de las que vamos a obtener los n-gramas.
            n_gramm (int): Total de gramas (tokens) en cada tupla (n-grama).
            att (str): Atributo del Token a evaluar, predeterminado text.
            condition (func): Condición de limpieza del Token.

        Return:
            Conteo de ocurrencias de los n-gramas en las oraciones.
        """
        return Counter([g for s in sentences for g in self.n_gram_4_sent([t for t in s if condition(t)], n_gramm, att)])

    def DiGraph_measurament(self, root_book: str, condition: Callable,
                            keys_digraph: list = ['Novela', 'Orden', 'Size', 'Grado prom', 'Grado prom in', 'Grado prom out', 'Coef agrp prom',
                                            'Densidad', 'Orden GFC', 'diámetro', 'long tray prom']) -> dict:
        """
        Construcción y análisis de las medidas del grafo dirigido.

        Args:
            root_book (str): Ruta del archivo con la novela.
            condition (func): Condición de limpieza del Token.
            keys_digraph (list of str, optional): Lista con las llaves (medidas) del diccionario que se devolverá.

        Return:
            dict: Resultados de la novela convertida en grafo dirigido de networkx.
        """
        Dirigido_actual = dict.fromkeys(keys_digraph)                                   # Diccionario de resultados.
        novel = Book(root_book, condition)                                              # Procesamiento de la novela.
        Dirigido_actual['Novela'] = novel.name_novel                                    # Nombre de la novela.
        narrativa = self.separate_novel(novel, True)
        sentences_n = [sent for chap in narrativa for sent in chap]                     # Lista plana de la oraciones en la novela.
        # Las aristas del grafo dirigido estan dadas por los bigramas en las oraciones.
        edges_dirigido = [bigram for sent in sentences_n for bigram in self.n_gram_4_sent([token for token in sent if condition(token) and token.pos_ != 'SYM' and token.pos_ != 'NUM'], 2, 'text')]
        G = nx.DiGraph()
        G.add_edges_from(edges_dirigido)                                                # Construcción del grafo dirigido mediante sus aristas.        
        #   Medidas del grafo
        Dirigido_actual['Orden'] = G.order()                                            # Orden
        # Distribucione de grados entrantes y salientes
        Dirigido_actual['Grado prom in'] = sum(dict(G.in_degree()).values()) / G.order()
        Dirigido_actual['Grado prom out'] = sum(dict(G.out_degree()).values()) / G.order()
        Dirigido_actual['Grado prom'] = sum(dict(G.degree()).values()) / G.order()
        Dirigido_actual['Size'] = G.size()      # Tamaño
        Dirigido_actual['Coef agrp prom'] = nx.average_clustering(G)                    # Coeficiente de agrupamiento promedio.
        Dirigido_actual['Densidad'] = nx.density(G)                                     # Densidad
        # De todos los subgrafos débilmente conexos se toma el mas grande
        subG = G.subgraph(max(list(nx.weakly_connected_components(G)), key=len))
        # De todos los componentes fuertemente conexos del subgrafo más grande, se toma el mayor
        subGSCC = G.subgraph(max(list(nx.strongly_connected_components(subG)), key=len))
        n = subGSCC.order()                                                             # Orden del componente fuertemente conexo más grande
        Dirigido_actual['Orden GFC'] = n
        # Optimizando el diámetro y la longitud de trayectoría promedio.
        diameter = 0
        total = 0
        # De todos los pares de nodo
        for _, d in nx.all_pairs_shortest_path_length(subGSCC):
            diameter = max(diameter, max(d.values()))   # Me quedo con el más valor más grande para el diámetro
            total += sum(d.values())                    # Suma todos los valores de los caminos de pares de nodos
        avg_path = total / (n*(n-1))                    # ormula de LTP = $ \frac{1}{n(n-1)} * \sum{d(i,j)} $
#        Dirigido_actual['diámetro'] = nx.diameter(subGSCC)                              # Diámetro de la red.
        Dirigido_actual['diámetro'] = diameter
#        Dirigido_actual['long tray prom'] = nx.average_shortest_path_length(subGSCC)    # Longitud de trayectoria promedio.
        Dirigido_actual['long tray prom'] = avg_path
        # Muestra la figura del grafo
#        nx.draw(G, with_labels=False, node_color='lightblue', edge_color='gray', arrowsize=20)
#        plt.show()
        return Dirigido_actual

    def DiGraf_Analisis(self, root_path: str, condition: Callable) -> pd.DataFrame:
        """
        Análisis de todas las novelas del autor en forma de grafos dirigidos.

        Args:
            root_path (str): Ruta de la carpeta con los  archivos de las novelas.
            condition (func): Condición de limpieza del Token.
       
        Returns:
            pd.DataFrame: Data Frame con los resultados de todas las novelas del autor.
        """
        Dirigidos_ = []
        for root_book in list_path_text(root_path):
            Dirigidos_.append(self.DiGraph_measurament(root_book, condition))
            print(f'Termine de analizar la novela {root_book.split(".")[1]}')
        return pd.DataFrame(Dirigidos_)
   
    def hypergraph(self, text_: list, att: str, keys: list) -> dict:
        """
        Genera el hipergrafo de la novela, dependiendo el atributo (hiperaristas).

        Args:
            text_ (list of Token): Lista de todos los tokens ya etiquetados de la novela.
            att (str): Atributo del Token a evaluar, sólo tiene sentido con pos_, tag_ y dep_.
            keys (list of str): Lista de hiperaristas que debe contener la red.

        Return:
            dict: Hipergrafo, donde las llaves son las hiperaristas y los valores los nodos etiquetados con esa llave.
        """
        dict_att = {k:[] for k in keys}
        for token in text_:
            if getattr(token, att) in dict_att.keys():
                dict_att[str(getattr(token, att))] += [token.text]              # Añade el token a su hiperarista correspondiente.
        llaves = list(dict_att.keys())                                          # hiperaristas
        valores = [sorted(set(nodes)) for nodes in list(dict_att.values())]     # Nodos únicos en cada hiperarista.
        return dict(sorted(zip(llaves, valores)))                              
   
    def paint_hypergraph(self, H: hnx.Hypergraph, att: str, name_novel: str, is_murdoch: bool =True,
                         with_node_labels: bool =False, with_edge_labels: bool =True, figsize: tuple= (18, 10)) -> None:
        """
        Dibuja el hipergrafo.

        Args:
            H (hnx.Hypergraph): Hipergrafo de hipernetx.
            att  (str): Atributo del Token a evaluar, sólo tiene sentido con pos_, tag_ y dep_.
            name_novel (str): Nombre de la novela.
            is_Murdoch (bool, optional): True sí la autora es IM, False si es PDJ, predeterminado True.
            with_node_labeles (bool, optional): True sí se activan las etiquetas de los nodos, False en otro caso (eoc).
            width_adge_labels (bool, optional): True sí se activan las etiquetas de las hiperaristas, False en otro caso (eoc).
            figsize (tuple): Tupla con el ancho y alto de la figura.
        """
        plt.subplots(figsize=figsize)
        hnx.draw(H,
                with_node_labels=with_node_labels,
                with_edge_labels=with_edge_labels,)
                #  edge_label_kwargs={'fontsize':12})
        plt.title(f'Hipergrafo de la narrativa de las categorías {att} \nen la novela {name_novel} de {"IM" if is_murdoch else "PD James"}')
        plt.show()


    def complete_matix(self, matrix: np.ndarray) -> np.ndarray:
        """
        Toma la matriz, le suma su transpuesta y le resta la diagonal (para evitar el doble conteo de la suma).

        Args:
            matrix (np.ndarray): Arreglo de arreglos con los renglones de la matriz.
       
        Returns:
            np.ndarray: Matriz simétrica por la diagonal, sí la matriz entrante era una matriz diagonal superior o inferior.
        """
        matrix = matrix + matrix.T - np.diag(np.diag(matrix))
        return matrix
   
    def frame_hyperedges(self, matrix: np.ndarray, h_G: hnx.Hypergraph):
        """
        Convierte la matriz de intersecciones en un dataframe y encuentras todas las posiciones con valor = 0.
       
        Args:
            matrix (np.ndarray): Matriz de intersecciones.
            h_G (hnx.Hypergraph): Hipergrafo de hypernetx.

        Returns:
            df (pd.DataFrame): Dataframe de intersecciones.
            mask (pd.DataFrame): Máscara con los valores igual a 0 en la matriz.
        """
        df = pd.DataFrame((matrix.tolist()), columns=list(h_G.edges), index = list(h_G.edges))
        mask = df == 0
        return df, mask
   
    def heat_map(self, figsize: tuple, df: pd.DataFrame, title: str, mask: pd.DataFrame, vmin: float=0, vmax: float=2) -> None:
        """
        Mapa de calor del DataFrame.

        Args:
            figsize (tuple): Tamaño del mapa de calor (ancho y alto).
            df (pd.DataFrame): Data Frame con los valores en el mapa de calor.
            title (str): Título de la figura.
            mask (pd.DataFrame): Dataframe booleano con la información de los valores igual a 0 en el dataframe.
            vmin (float): valor mínimo del mapa de calor.
            vmax (float): valor máximo del mapa de calor.
        """
        plt.figure(figsize=figsize)
        sns.heatmap(df, annot=True, cmap="turbo", vmin= vmin, vmax= vmax)
        sns.heatmap(df, mask=~mask, cmap="Reds", cbar=False)
        # Número de hiperaristas
        n = df.shape[0]
        # Máscara de la diagonal
        diag_mask = np.eye(n, dtype=bool)
        # Heatmap para la diagonal
        sns.heatmap(
            df,
            mask=~diag_mask,  # solo diagonal
            annot=True,
            cmap= "Greys",      
            cbar=False,
            linewidths=0.5
        )
        plt.title(title)
        plt.show()


    def hypergraph_metrics(self, root_book: str, att: str, figsize: tuple, condition: Callable, keys: list, show_matrix_and_metric: bool = False):
        """
        Convierte una novela en hipergrafo y obtiene algunas de sus medidas estructurales.

        Args:
            root_book (str): Ruta de la novela a analizar.
            att (str): Atributo de Token a evaluar.
            figsize (tuple): Alto y ancho de la figura.
            condition (func): Condición de limpieza del Token.
            keys (list of str): Lista de hiperaristas que debe tener el hipergrafo.
            show_matrix_and_metric (bool, optional): True si desea mostrar las matrices y las medidas, False en caso contrario, predeterminado False.

        Returns:
            metrics (dict): Medidas en el hipergrafo.
            df_intersection (pd.DataFrame): Matriz de intersecciones dividida el orden.
            df_incidence (pd.DataFrame): Matriz de incidencias.
            df_ady (pd.DataFrame): Matriz de adyacencias.
            df_jaccar (pd.DataFrame): Matriz de intersecciones Jaccard.
            df_ovearlap (pd.DataFrame): Matriz de intersecciones Overlap.
        """
        metrics = dict.fromkeys(['Grado min', 'Grado max', 'Grado prom'], None)
        df_incidence = None
        df_ady = None
        novel = Book(root_book, condition)                                          # Procesamiento de novela.
        narrativa = self.separate_novel(novel, True)
        text_plane = [t for chap in narrativa for sent in chap for t in sent if condition(t)]
        h_G = hnx.Hypergraph(self.hypergraph(text_plane, att= att, keys= keys))     # Hipergrafo
        # Matriz de intersección entre hiperaristas inicializada
        m_zeros = [[0 for _ in range(len(h_G.edges))] for _ in range(len(h_G.edges))]
        matriz = copy.deepcopy(m_zeros)
        matriz_jaccar = copy.deepcopy(m_zeros)
        matriz_ovearlap = copy.deepcopy(m_zeros)
        edges = list(h_G.edges)                                                     # Hiperaristas
        for col, edge1 in enumerate(edges):
            for row, edge2 in enumerate(edges[col:]):
                e1 = set(h_G.edges[edge1])
                e2 = set(h_G.edges[edge2])
                # Intersección entre hiperaristas
                matriz_jaccar[col][row + col] = len(e1 & e2) / len(e1 | e2)
                matriz[col][row + col] = len(e1 & e2) / h_G.order()
                matriz_ovearlap[col][row + col] = len(e1 & e2) / min(len(e1), len(e2))
        matriz_ovearlap = self.complete_matix(np.array(matriz_ovearlap))
        matriz = self.complete_matix(np.array(matriz))
        matriz_jaccar = self.complete_matix(np.array(matriz_jaccar))
        df_ovearlap, mask_ovearlap = self.frame_hyperedges(matriz_ovearlap, h_G)
        df_intersection, mask = self.frame_hyperedges(matriz, h_G)
        df_jaccar,  mask_jaccar  = self.frame_hyperedges(matriz_jaccar, h_G)
        if show_matrix_and_metric:
            self.heat_map(figsize, df_ovearlap.round(4), f'Matriz Ovearlap de las categorías {att} \nen la novela {novel.name_novel}', mask_ovearlap, vmin= df_ovearlap.min().min(), vmax= df_ovearlap.max().max())
            self.heat_map(figsize, df_jaccar.round(4), f'Matriz Jaccar de las categorías {att} \nen la novela {novel.name_novel}', mask_jaccar, vmin= df_jaccar.min().min(), vmax= df_jaccar.max().max())
            self.heat_map(figsize, df_intersection.round(6)*100, f'Porcentaje de nodos intersectados entre las categorías {att} \nen la novela {novel.name_novel}', mask)
            metrics['Orden'] = h_G.order()                                              # Orden.
            for e in h_G.edges:
                metrics[f'{e} % Nodos'] = (h_G.size(e)/h_G.order())*100                 # Porcentaje de nodos en cada hiperarista.        
            # Distribución de grado en los nodos
            degree = {n: h_G.degree(n) for n in h_G.nodes()}
            degree_min = min(degree.values())
            metrics['Grado min'] = degree_min
            degree_max = max(degree.values())
            metrics['Grado max'] = degree_max
            degree_mean = sum(degree.values())/len(degree)
            metrics['Grado prom'] = degree_mean
            for g in set(list(degree.values())):
                act_nodes = [d[0] for d in degree.items() if d[1]==g]
                metrics[f'% de nodos con grado {g}'] = (len(act_nodes)/h_G.order())*100
            # Incidencia del hipergrafo
            df_incidence = h_G.incidence_dataframe()
            #Adyacencia del hipergrafo
            df_ady = h_G.adjacency_matrix()
            df_ady = pd.DataFrame(df_ady.toarray())
            df_ady.columns = h_G.nodes()
            df_ady.index = h_G.nodes()
        return metrics, df_intersection, df_incidence, df_ady, df_jaccar, df_ovearlap

    def all_Hyper(self, path_root: str, att: str, condition: Callable, figsize: tuple, keys: list, show_matrix_and_metric: bool = False) -> pd.DataFrame:
        """
        Convierte las novelas en hipergrafo, las analiza y captura las medidas estructurales en un dataframe que tiene como renglones
        las medidas del grafo de dicha novela.

        Args:
            path_root (str): Ruta de la carpeta que contiene los archivos de las novelas.
            att (str): Atributo de Token a evaluar.
            condition (func): Condición de limpieza del Token.
            figsize (tuple): Ancho y alto de la figura.
            keys (list of str): Lista de hiperaristas que se espera tenga el hipergrafo.
            show_matrix_and_metric (bool, optional): True si desea mostrar las matrices y las medidas, False en caso contrario, predeterminado False.

        Returns:
            pd.DataFrame: Data Frame con las medidas de los hipergrafos en las novelas.
        """
        medidas = []
        novelas = []        
        for path in list_path_text(path_root):
            metrics, df_intersection, df_incidence, df_ady, df_jac, df_ovear = self.hypergraph_metrics(root_book = path, att= att, figsize=figsize, condition=condition, keys= keys, show_matrix_and_metric= show_matrix_and_metric)
            name_novel = path.split('.')[-3].strip().replace(' ','_').replace(',','')
            novelas.append(name_novel)
            medidas.append(metrics)
            print(f'Termine de analizar el hipergrafo de la novela {name_novel}')
        return pd.DataFrame(medidas, index = novelas).fillna(0)
    
    def show_matriz_hf(self, data: list, distance_metric: Callable, name_matrix: str, labels: list, att: str):
        """
        Usa el método show_matrix_similarity y matrix_distance de la clase Similarity para mostras las matrices de intersecciones
        
        Args:
            data (list of float): Lista con los valores de la matriz triangular superior (con diagonal).
            distance_metric (func): Método para calcular la similitud entre dos vecotres (distancia coseno o jensen-shannon).
            name_matrix (str): nombre de la distancia que se utiliza
            labels (list of str): Etiquetas para el eje x.
            att (str): Atributo de Token a evaluar.
        """
        self.show_matrix_similarity(self.matrix_distance(labels, data, distance_metric), name_matrix, labels, att)

    def similarity_intersections(self, path_root: str, att: str, categories: list, condition: Callable, show_matrix_and_metric: bool = False):
        """
        Obtiene las intersecciones (general, Jaccard y overlpap) del hipergrafo en cada una de las novelas.
        
        Args:
            path_root (str): Ruta de la carpeta que contiene los archivos de las novelas.
            att (str): Atributo de Token a evaluar.
            categories (list of str): Lista de hiperaristas (categorías gramaticales o de dependencias) a tomar en cuenta.
            condition (func): Condición de limpieza del Token.
            show_matrix_and_metric (bool, optional): True si desea mostrar las matrices y las medidas, False en caso contrario, predeterminado False.
        """
        Inter = []
        Jaccard = []
        Overlap = []
        labels = []
        for root_book in list_path_text(path_root)[:]:
            name_novel = root_book.split('.')[-3]
            _, df_intersection, _, _, df_jac, df_ovear = self.hypergraph_metrics(root_book = root_book, att= att, figsize=(32, 30), condition=condition, keys= categories, show_matrix_and_metric= show_matrix_and_metric)
            # Se agrega una tupla con la matriz triangula superiror (incluyendo la diagonal) como un vector aplanado y el nombre de la novela
            labels.append(name_novel)
            Inter.append(df_intersection.to_numpy()[np.triu_indices_from(df_intersection.to_numpy(), k=0)])
            Jaccard.append(df_jac.to_numpy()[np.triu_indices_from(df_jac.to_numpy(), k=0)])
            Overlap.append(df_ovear.to_numpy()[np.triu_indices_from(df_ovear.to_numpy(), k=0)])
            print(f'termine {name_novel}')
        num_lab = [i+1 for i in range(len(labels))]
        self.show_matriz_hf(Inter, self.distance_cosine, 'coseno en las interseeciones (general)\n de las HFs', num_lab, att) 
        self.show_matriz_hf(Inter, self.distance_JensenShannon, 'Jensen-Shannon en las interseeciones (general)\n en las HFs', num_lab, att)
        self.show_matriz_hf(Jaccard, self.distance_cosine, 'coseno en las interseeciones (Jaccard) \nen las HFs', num_lab, att)
        self.show_matriz_hf(Jaccard, self.distance_JensenShannon, 'Jensen-Shannon en las interseeciones (Jaccard) \nen las HFs', num_lab, att)
        self.show_matriz_hf(Overlap, self.distance_cosine, 'coseno en las interseeciones (Overlap) \nen las HFs', num_lab, att)
        self.show_matriz_hf(Overlap, self.distance_JensenShannon, 'Jensen-Shannon en las interseeciones (Overlap) \nen las HFs', num_lab, att)