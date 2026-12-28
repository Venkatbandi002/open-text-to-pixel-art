"""Original indexed sprites for a small, reproducible overfitting experiment."""
from PIL import Image, ImageColor

BACKGROUND = "#20243b"
COLORS = {
    "red": ("#8a294b", "#e74959", "#ff9775"),
    "blue": ("#344aa4", "#428df4", "#7ae4ff"),
    "green": ("#12635a", "#26ba79", "#b4f574"),
    "purple": ("#603096", "#b15aec", "#f9aafa"),
}
FIXED = {
    ".": BACKGROUND, "#": "#0e1022", "*": "#fff9df",
    "g": "#ad5833", "G": "#ffc44f", "Y": "#ffed98",
    "s": "#536084", "S": "#a2bad4", "W": "#daf5ff",
}

SPRITES = {
    "potion": """
    ######
    #YGGg#
    #GGgg#
   #WWSSSs#
    #W.Ss#
    #W.Ss#
   #W...Ss#
  #W.....Ss#
 #W*333222Ss#
 #W*3222221s#
 #W32222211s#
 #S22222111s#
  #s111111s#
   #ssssss#
    ######
""",
    "shield": """
       ##
     ##YY##
   ##YYGGGG##
 ##YYGGggggGG##
 #YGg3322221gG#
 #YG332222211G#
 #YG322YY2211G#
 #YG22YYYY211G#
 #GG122GG2111g#
  #Gg12GG111g#
  #YGg12211Gg#
   #YGg111Gg#
    #YGGgGg#
     #GGgg#
       ##
""",
    "crystal": """
       #
      #*#
     #*32#
    #*3322#
   #W333221#
  #W33332211#
  #333322211#
  #322222211#
  #322222111#
  #322221111#
   #2222111#
    #22111#
     #211#
      #1#
       #
""",
    "sword": """
            ###
           #*3#
          #*32#
         #*321#
        #*321#
       #*321#
   ## #*321#
   #Y#*321#
   #GG321#
    #gGG#
   #g##GG##
  #Gg# #gG#
 #Yg#   ###
 #G#
 ##
""",
    "ring": """
     ######
    #*33322#
   #*3322211#
   #33222111#
    #221111#
   #YYGGGGGg#
  #YGggggggGg#
 #YGg######GGg#
 #YG#      #Gg#
 #GG#      #Gg#
 #GG#      #Gg#
  #GG#    #Gg#
   #GG####Gg#
    #GGGGgg#
     ######
""",
    "book": """
   ###########
  #W********#1#
 #WSSSSSSSS#21#
 ###########21#
 #332222222#21#
 #3G222222G#21#
 #3222Y2222#21#
 #322YGY222#21#
 #32YGGGY22#21#
 #222YgY222#21#
 #2222g2222#21#
 #2G222222G#21#
 #211111111#1#
 ############
""",
    "mushroom": """
     ######
   ##333322##
  #3**3322**2#
 #3****322**21#
 #33**22222221#
 #322222**2221#
#222222****2211#
#2**2222**22211#
#11111111111111#
 ##gggggggggg##
   ###YGGg###
     #*YGg#
    #**YYGg#
    #*YYGGg#
     ######
""",
    "treasure chest": """
   ##########
  #Y3333333YG#
 #Y32222222GYg#
 #G22222222GGg#
 #G22222222GGg#
 #G11111111GGg#
 #YYYYYYYYYGGg#
 #gggg###ggggg#
 #G22#YGG#2GGg#
 #G22#G#g#2GGg#
 #G22#Ggg#2GGg#
 #G221###11GGg#
 #GGGGGGGGGGgg#
  ############
""",
    "heart": """
  ####    ####
 #3332#  #3322#
#3**332##332221#
#3*332222222221#
#33322222222211#
#32222222222111#
 #222222222111#
  #2222222111#
   #22222111#
    #222111#
     #2111#
      #11#
       ##
""",
}


def pilot():
    for family, sprite in SPRITES.items():
        rows = sprite.strip("\n").splitlines()
        left = (16 - max(map(len, rows))) // 2
        top = (16 - len(rows)) // 2
        for color, shades in COLORS.items():
            colors = FIXED | dict(zip("123", shades))
            palette = {key: ImageColor.getrgb(value) for key, value in colors.items()}
            image = Image.new("RGB", (16, 16), BACKGROUND)
            for y, row in enumerate(rows, top):
                for x, symbol in enumerate(row, left):
                    if symbol != " ":
                        image.putpixel((x, y), palette[symbol])
            yield image, {
                "id": f"{family.replace(' ', '-')}-{color}",
                "family": family,
                "color": color,
                "caption": f"a {color} {family}, pixel art inventory icon on a dark background",
                "source": "pixelart/icons.py",
                "license": "original project artwork, no separate license specified",
            }
