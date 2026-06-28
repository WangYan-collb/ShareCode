import pymysql
db = pymysql.connect(host='localhost',user='root',password='20010104',database='analysis')
dtable='data'
def insert(step,state,reward,action,speed,simulation_time):
    state1=state[0]
    state2=state[1]
    state3=state[3]
    # print("Action:", action)
    # print("Action length:", len(action))
    if isinstance(action, list):
        # 如果是列表，则将列表中的元素赋值给变量
        # 假设只取列表中的第一个元素
        if action:
            action = action[0]
        else:
            # 如果列表为空，则将action设为None或其他默认值
            action = action
    if isinstance(speed, list):
        # 如果是列表，则将列表中的元素赋值给变量
        # 假设只取列表中的第一个元素
        if speed:
            speed = speed[0]
        else:
            # 如果列表为空，则将action设为None或其他默认值
            speed = speed
    if len(action)==0:
        sql = "insert into data (step,state1,state2,state3,action,reward,speed_limit) values ('%f','%f','%f','%f','%.4f','%f','%.4f');" % (step,state1,state2,state3,0,reward,0)
    else:
    # sql="insert into %s"+dtable+"(state1,state2,state3,action,reward,speed limit)"+" VALUES ("+str(state[0])+","+str(state[1])+","\
    #        +str(state[2])+","+str(action[0])+","+str(reward)+","+str(speed[0])+")"
        sql = "insert into data (step,state1,state2,state3,action,reward,speed_limit) values ('%f','%f','%f','%f','%.4f','%f','%.4f');" % (
        step, state1, state2, state3, action, reward, speed)
        # sql = "insert into data (step,state1,state2,state3,action,reward,speed_limit) values ('%s','%s','%s','%s','%s','%s','%s');" % (str(step),str(state[0]),str(state[1]), str(state[2]),str(action),str(reward),str(speed))
    # print(sql)
    try:
        cursor1 = db.cursor()
        cursor1.execute("SELECT COUNT(*) FROM data")
        num_rows = cursor1.fetchone()[0]
        max_rows = simulation_time
        if num_rows > max_rows:
            cursor2 = db.cursor()
            cursor2.execute("TRUNCATE TABLE data")  # This clears all rows from the table
            db.commit()

        cursor =db.cursor()
        cursor.execute(sql)
        db.commit()
    except Exception as e:
        db.rollback()
        print(e)

