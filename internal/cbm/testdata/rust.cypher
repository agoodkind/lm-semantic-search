MATCH (caller:Function {name:'dispatch'})-[:CALLS]->(target) RETURN target.qualified_name LIMIT 10
