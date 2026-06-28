import pymysql
db = pymysql.connect(host='localhost',user='root',password='20010104',database='analysis')
dtable='td3_data'
def insert(step,state,reward,action,speed,simulation_time):
    print("Action:", action)
    print("Action length:", len(action))
    if len(action)==0:
        sql = "insert into td3_data (step,state1,state2,state3,action,reward,speed_limit) values ('%f','%f','%f','%f','%.4f','%f','%.4f');" % (
        step, state[0], state[1], state[2], 0, reward, 0)
    else:
    # sql="insert into %s"+dtable+"(state1,state2,state3,action,reward,speed limit)"+" VALUES ("+str(state[0])+","+str(state[1])+","\
    #        +str(state[2])+","+str(action[0])+","+str(reward)+","+str(speed[0])+")"
        sql = "insert into td3_data (step,state1,state2,state3,action,reward,speed_limit) values ('%f','%f','%f','%f','%.4f','%f','%.4f');" % (
        step, state[0], state[1], state[2], action, reward, speed)
    # print(sql)
    try:
        cursor1 = db.cursor()
        cursor1.execute("SELECT COUNT(*) FROM td3_data")
        num_rows = cursor1.fetchone()[0]
        max_rows = simulation_time
        if num_rows > max_rows:
            cursor2 = db.cursor()
            cursor2.execute("TRUNCATE TABLE td3_data")  # This clears all rows from the table
            db.commit()

        cursor =db.cursor()
        cursor.execute(sql)
        db.commit()
    except Exception as e:
        db.rollback()
        print(e)

