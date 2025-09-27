import pygame
import sys
from pygame.locals import *
import numpy as np
from keras.models import load_model
import cv2

pygame.init()

WINDOW_SIZE_X = 640
WINDOW_SIZE_Y = 480
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BOUNDARY_INC = 5
IMAGE_SAVE = False  
PREDICT = True
IMAGE_COUNT = 1

try:
    FONT = pygame.font.Font('freesansbolt.tff', 18)
except:
    FONT = pygame.font.Font(None, 18)  
MODEL_PATH = '/Users/kushal/Desktop/recog/bestmodel.keras'
try:
    MODEL = load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model from {MODEL_PATH}: {e}")
    MODEL = None
    PREDICT = False

LABELS = {
    0:'zero', 1:'one', 2:'two', 3:'three', 4:'four', 5:'five', 6:'six', 7:'seven', 8:'eight', 9:'nine'}

IS_WRITING = False
NUMBER_X_COORD = [] 
NUMBER_Y_COORD = [] 
DISPLAY_SURFACE = pygame.display.set_mode((WINDOW_SIZE_X, WINDOW_SIZE_Y))
pygame.display.set_caption("Digit Board")
DISPLAY_SURFACE.fill(WHITE)

def main_loop():
    global IS_WRITING, NUMBER_X_COORD, NUMBER_Y_COORD, IMAGE_COUNT

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == MOUSEBUTTONDOWN:
                IS_WRITING = True
                NUMBER_X_COORD = []
                NUMBER_Y_COORD = []
            if event.type == MOUSEBUTTONUP:
                IS_WRITING = False

                if not NUMBER_X_COORD:
                    continue  
                sorted_x = sorted(NUMBER_X_COORD)
                sorted_y = sorted(NUMBER_Y_COORD)
                rect_min_x = sorted_x[0] - BOUNDARY_INC
                rect_max_x = sorted_x[-1] + BOUNDARY_INC
                rect_min_y = sorted_y[0] - BOUNDARY_INC
                rect_max_y = sorted_y[-1] + BOUNDARY_INC
                rect_min_x = max(0, rect_min_x)
                rect_max_x = min(WINDOW_SIZE_X, rect_max_x)
                rect_min_y = max(0, rect_min_y)
                rect_max_y = min(WINDOW_SIZE_Y, rect_max_y)

                if rect_max_x <= rect_min_x or rect_max_y <= rect_min_y:
                    continue
                pixels = pygame.PixelArray(DISPLAY_SURFACE)

                image_array = np.array(pixels[rect_min_x:rect_max_x, rect_min_y:rect_max_y]).T.astype(float)
                del pixels

                if IMAGE_SAVE:
                    sub_surface = DISPLAY_SURFACE.subsurface((rect_min_x, rect_min_y, rect_max_x - rect_min_x, rect_max_y - rect_min_y))
                    img_str = pygame.image.tostring(sub_surface, 'RGB')
                    img_np = np.frombuffer(img_str, dtype=np.uint8).reshape((sub_surface.get_height(), sub_surface.get_width(), 3))
                    gray_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                    cv2.imwrite(f'image_{IMAGE_COUNT}.png', gray_img)
                    IMAGE_COUNT += 1

                if PREDICT and MODEL is not None:

                    sub_surface = DISPLAY_SURFACE.subsurface((rect_min_x, rect_min_y, rect_max_x - rect_min_x, rect_max_y - rect_min_y))
                    img_str = pygame.image.tostring(sub_surface, 'RGB')
                    image_np = np.frombuffer(img_str, dtype=np.uint8).reshape((sub_surface.get_height(), sub_surface.get_width(), 3))
                    
                    image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
                    
                    image_20x20 = cv2.resize(image_gray, (20, 20), interpolation=cv2.INTER_AREA)
                    image_padded = np.pad(image_20x20, pad_width=4, mode='constant', constant_values=0)
                    image = cv2.resize(image_padded, (28, 28), interpolation=cv2.INTER_AREA)
                    image_normalized = (255 - image) / 255.0 
                    image_for_predict = image_normalized.reshape(1, 28, 28, 1)
                    prediction = MODEL.predict(image_for_predict)
                    predicted_index = np.argmax(prediction)
                    label = LABELS.get(predicted_index, 'Unknown') 

                    text_surface = FONT.render(label, True, RED, WHITE)
                    text_rect_obj = text_surface.get_rect()
                    text_rect_obj.left = rect_min_x
                    text_rect_obj.bottom = rect_min_y

                    DISPLAY_SURFACE.blit(text_surface, text_rect_obj)
                
            if event.type == MOUSEMOTION and IS_WRITING:
                x_coord, y_coord = event.pos
                pygame.draw.circle(DISPLAY_SURFACE, BLACK, (x_coord, y_coord), 4, 5) 

                NUMBER_X_COORD.append(x_coord)
                NUMBER_Y_COORD.append(y_coord)

            if event.type == KEYDOWN:
                if event.key == K_n or event.key == K_ESCAPE:
                    DISPLAY_SURFACE.fill(WHITE)
                    IS_WRITING = False
                    NUMBER_X_COORD = []
                    NUMBER_Y_COORD = []

        pygame.display.update()

if __name__ == "__main__":
    main_loop()

