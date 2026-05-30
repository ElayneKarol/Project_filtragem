import cv2
import numpy as np

def pipeline_1_hsv_clahe(img_rgb):
    """
    Pipeline 1: Foco em Processamento de Histograma (Luminosidade) + Modelo de Cor.
    Muito eficiente para variações globais de iluminação e ruído Gaussiano.
    
    Categorias do Item 4 atendidas:
      - Processamento de Histogramas (CLAHE)
      - Filtros de Suavização (Gaussiano)
    """
    # 1. Conversão de Espaço de Cor: RGB para HSV
    # Permite separar a informação cromática (H, S) da luminosidade/brilho (V).
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(img_hsv)
    
    # 2. Processamento de Histograma: CLAHE no canal V
    # Equaliza localmente o contraste sem distorcer as cores reais do leite/ágar.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v_equalizado = clahe.apply(v)
    
    # Reconstrói a imagem HSV com a luminosidade corrigida
    img_hsv_corrigida = cv2.merge([h, s, v_equalizado])
    
    # 3. Filtro de Suavização: Gaussiano
    # Reduz o impacto do ruído aditivo simulado anteriormente.
    img_hsv_suave = cv2.GaussianBlur(img_hsv_corrigida, (5, 5), 0)
    
    # 4. Segmentação por Limiarização Multicanal (Modelo de Cor)
    # Definimos faixas de corte nos três canais HSV para isolar as colônias.
    # Nota: Em placas de Petri típicas do AGAR, colônias variam de creme a amarelo/branco.
    # Esses limites filtram o fundo e mantêm apenas as estruturas microbianas.
    limite_inferior = np.array([0, 10, 60])
    limite_superior = np.array([180, 255, 255])
    
    # O cv2.inRange gera automaticamente uma matriz binária uint8 de um canal (0 e 255)
    mascara_binaria = cv2.inRange(img_hsv_suave, limite_inferior, limite_superior)
    
    return mascara_binaria


def pipeline_2_restauracao_colorimetria(img_rgb):
    """
    Pipeline 2: Foco em Filtros de Restauração + Segmentação por Colorimetria.
    Desenvolvido cirurgicamente para aniquilar o ruído Sal e Pimenta e isolar bordas.
    
    Categorias do Item 4 atendidas:
      - Filtros de Restauração (Mediana)
      - Detecção de Bordas (Canny)
    """
    # 1. Filtro de Restauração: Mediana no RGB
    # Substitui cada pixel pela mediana da vizinhança, extirpando picos de intensidade (Sal e Pimenta).
    img_restaurada = cv2.medianBlur(img_rgb, 5)
    
    # 2. Segmentação por Colorimetria (Distância Euclidiana de Cor no Espaço RGB)
    # Definimos a assinatura de cor RGB média das colônias que queremos buscar.
    # Exemplo para colônias de tom creme/esbranquiçado:
    cor_referencia = np.array([210, 210, 190], dtype=np.float64)
    
    # Calculamos a distância Euclidiana 3D para cada pixel:
    # d = sqrt((R - R_ref)^2 + (G - G_ref)^2 + (B - B_ref)^2)
    distancias = np.sqrt(np.sum((img_restaurada.astype(np.float64) - cor_referencia) ** 2, axis=2))
    
    # Se a distância for menor que o raio de tolerância, pertence à colônia (255), senão fundo (0)
    raio_tolerancia = 65.0
    mascara_binaria = np.where(distancias < raio_tolerancia, 255, 0).astype(np.uint8)
    
    # 3. Detecção de Bordas: Canny
    # Mapeia as transições abruptas na imagem restaurada.
    bordas = cv2.Canny(img_restaurada, 30, 100)
    
    # 4. Refinamento de Segmentação
    # Subtraímos as bordas detectadas para forçar a desconexão de colônias vizinhas que estejam coladas.
    mascara_final = cv2.subtract(mascara_binaria, bordas)
    
    return mascara_final